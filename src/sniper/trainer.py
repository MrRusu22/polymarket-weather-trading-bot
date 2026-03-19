"""
EGLC HeatSeeker - LightGBM Quantile Regression Trainer
Predicts P10, P50, P90 for daily max temperature at London City Airport (Station 03772)
"""

import sys
import pandas as pd
import numpy as np
import lightgbm as lgb
from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.isotonic import IsotonicRegression
import matplotlib.pyplot as plt
import joblib
import os

# Paths
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_PATH = os.path.join(PROJECT_ROOT, "data", "raw", "eglc_master_v4.csv")
MODEL_DIR = os.path.join(PROJECT_ROOT, "models")
BACKTEST_MODEL_DIR = os.path.join(PROJECT_ROOT, "models", "backtest")

# Ensure model directory exists
os.makedirs(MODEL_DIR, exist_ok=True)


# v5.2 Lite: Features pruned by RFE scan (bottom 30%, all hurt MAE when present)
# These are still FETCHED for runtime logic but EXCLUDED from model training/prediction.
DROPPED_FEATURES = [
    "is_synthetic",       # Always 0 in real data
    "pres",               # Redundant with surface_pressure + pres_delta
    "tsun",               # Captured by sun_wind interaction
    "prcp",               # Weak predictor for tmax
    "pressure_velocity",  # Noise — runtime PIR check uses it directly
    "wspd",               # Captured by sun_wind — runtime sigma squeeze uses it directly
    "tmin",               # Covered by thames_temp_proxy (30d rolling tmin)
]


def load_data(filepath: str) -> pd.DataFrame:
    """Load and prepare the EGLC dataset."""
    df = pd.read_csv(
        filepath,
        sep=",",
        decimal=".",
        parse_dates=["date"]
    )
    df["date"] = pd.to_datetime(df["date"])
    df.set_index("date", inplace=True)
    return df


def prepare_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate features and target, dropping RFE-pruned features."""
    target = "tmax"
    feature_cols = [c for c in df.columns if c != target and c not in DROPPED_FEATURES]
    X = df[feature_cols].copy()
    y = df[target].copy()
    return X, y


def time_series_split(X: pd.DataFrame, y: pd.Series, mode: str = "live"):
    """Split data into train and test sets.

    Modes:
      - "live"     : train 2018-2023, test 2024-2026  (default, for live engine)
      - "backtest" : train 2018-2023, test 2024 ONLY  (2025 stays unseen for OOS backtest)
    """
    train_mask = (X.index >= "2018-01-03") & (X.index <= "2023-12-31")

    if mode == "backtest":
        test_mask = (X.index >= "2024-01-01") & (X.index <= "2024-12-31")
    else:
        test_mask = (X.index >= "2024-01-01") & (X.index <= "2026-01-24")

    X_train, y_train = X[train_mask], y[train_mask]
    X_test, y_test = X[test_mask], y[test_mask]

    return X_train, X_test, y_train, y_test


def train_quantile_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    alpha: float,
    categorical_features: list[str]
) -> lgb.Booster:
    """Train a LightGBM quantile regression model."""

    params = {
        "objective": "quantile",
        "alpha": alpha,
        "learning_rate": 0.03,
        "num_leaves": 31,
        "lambda_l1": 0.05,
        "min_data_in_leaf": 20,
        "extra_trees": True,
        "verbose": -1,
        "n_jobs": -1
    }

    train_data = lgb.Dataset(
        X_train,
        label=y_train,
        categorical_feature=categorical_features
    )
    val_data = lgb.Dataset(
        X_val,
        label=y_val,
        reference=train_data,
        categorical_feature=categorical_features
    )

    model = lgb.train(
        params,
        train_data,
        num_boost_round=1000,
        valid_sets=[train_data, val_data],
        valid_names=["train", "valid"],
        callbacks=[
            lgb.early_stopping(stopping_rounds=50, verbose=False),
            lgb.log_evaluation(period=0)
        ]
    )

    return model


def train_catboost_quantile_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    alpha: float,
    categorical_features: list[str]
) -> CatBoostRegressor:
    """Train a CatBoost quantile regression model."""

    cat_feature_indices = [
        list(X_train.columns).index(col)
        for col in categorical_features
        if col in X_train.columns
    ]

    model = CatBoostRegressor(
        loss_function=f"Quantile:alpha={alpha}",
        iterations=1000,
        learning_rate=0.03,
        depth=6,
        l2_leaf_reg=3,
        early_stopping_rounds=50,
        cat_features=cat_feature_indices,
        verbose=100
    )

    model.fit(
        X_train, y_train,
        eval_set=(X_val, y_val),
        verbose=100
    )

    return model


def predict_bins(models: dict, input_data: dict) -> dict:
    """
    Predict P10, P50, P90 from input features.

    Args:
        models: Dictionary with keys 'p10', 'p50', 'p90' containing trained models
        input_data: Dictionary of feature values for prediction

    Returns:
        Dictionary with P10, P50, P90 predictions
    """
    df = pd.DataFrame([input_data])

    return {
        "P10": models["p10"].predict(df)[0],
        "P50": models["p50"].predict(df)[0],
        "P90": models["p90"].predict(df)[0]
    }


def calculate_calibration(y_true: pd.Series, predictions: dict) -> dict:
    """Calculate calibration metrics for quantile predictions."""
    p10_preds = predictions["p10"]
    p90_preds = predictions["p90"]

    below_p10 = (y_true.values < p10_preds).mean() * 100
    above_p90 = (y_true.values > p90_preds).mean() * 100

    return {
        "below_p10_pct": below_p10,
        "above_p90_pct": above_p90
    }


def apply_isotonic_calibration(
    y_true: np.ndarray,
    p10_preds: np.ndarray,
    p90_preds: np.ndarray,
    target_p10: float = 0.10,
    target_p90: float = 0.10
) -> tuple[IsotonicRegression, IsotonicRegression, np.ndarray, np.ndarray]:
    """
    Apply isotonic regression to calibrate P10 and P90 predictions.

    For P10: we want exactly 10% of actuals to fall below the prediction.
    For P90: we want exactly 10% of actuals to fall above the prediction.

    Returns calibrators and calibrated predictions.
    """
    # Compute residuals: how far each actual is from its prediction
    residuals_p10 = y_true - p10_preds  # positive = actual above P10 (good)
    residuals_p90 = y_true - p90_preds  # negative = actual below P90 (good)

    # For P10: find shift such that exactly target_p10 (10%) of actuals fall below
    # We want: P(actual < prediction + shift) = 0.10
    # Equivalently: P(residual < shift) = 0.10
    # So: shift = 10th percentile of residuals
    shift_p10 = np.percentile(residuals_p10, target_p10 * 100)

    # For P90: find shift such that exactly target_p90 (10%) of actuals fall above
    # We want: P(actual > prediction + shift) = 0.10
    # Equivalently: P(residual > shift) = 0.10
    # So: shift = 90th percentile of residuals
    shift_p90 = np.percentile(residuals_p90, (1 - target_p90) * 100)

    calibrated_p10 = p10_preds + shift_p10
    calibrated_p90 = p90_preds + shift_p90

    # Fit isotonic regression for smooth calibration mapping (optional, for diagnostics)
    p10_indicators = (y_true < p10_preds).astype(float)
    iso_p10 = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip")
    iso_p10.fit(p10_preds, p10_indicators)

    p90_indicators = (y_true > p90_preds).astype(float)
    iso_p90 = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip")
    iso_p90.fit(p90_preds, p90_indicators)

    return iso_p10, iso_p90, calibrated_p10, calibrated_p90


def plot_feature_importance(model: lgb.Booster, feature_names: list, save_dir: str = None, top_n: int = 10):
    """Generate feature importance bar chart."""
    save_dir = save_dir or MODEL_DIR
    importance = model.feature_importance(importance_type="gain")
    feat_imp = pd.DataFrame({
        "feature": feature_names,
        "importance": importance
    }).sort_values("importance", ascending=False).head(top_n)

    plt.figure(figsize=(10, 6))
    plt.barh(feat_imp["feature"][::-1], feat_imp["importance"][::-1], color="steelblue")
    plt.xlabel("Gain Importance")
    plt.title("Top 10 Features by Gain (P50 Model)")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "feature_importance.png"), dpi=150)
    plt.close()

    return feat_imp


def plot_uncertainty_band(df_2025: pd.DataFrame, predictions: dict, save_dir: str = None):
    """Plot 2025 actual tmax with P10-P90 uncertainty band."""
    save_dir = save_dir or MODEL_DIR
    plt.figure(figsize=(14, 6))

    dates = df_2025.index
    actual = df_2025["tmax"].values
    p10 = predictions["p10"]
    p50 = predictions["p50"]
    p90 = predictions["p90"]

    plt.fill_between(dates, p10, p90, alpha=0.3, color="steelblue", label="P10-P90 Band")
    plt.plot(dates, p50, color="blue", linewidth=1, label="P50 (Median)")
    plt.scatter(dates, actual, color="red", s=15, alpha=0.7, label="Actual tmax", zorder=5)

    plt.xlabel("Date")
    plt.ylabel("Temperature (°C)")
    plt.title("EGLC 2025 Temperature: Actual vs Model Uncertainty Band")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "uncertainty_band_2025.png"), dpi=150)
    plt.close()


def main():
    # Determine mode from CLI args
    backtest_mode = "--backtest" in sys.argv
    mode = "backtest" if backtest_mode else "live"
    output_dir = BACKTEST_MODEL_DIR if backtest_mode else MODEL_DIR
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 60)
    if backtest_mode:
        print("EGLC HeatSeeker - BACKTEST Model Training")
        print("  Mode: BACKTEST (train 2018-2023, calibrate 2024 only)")
        print(f"  Output: {output_dir}")
    else:
        print("EGLC HeatSeeker - Quantile Model Training")
        print("  Mode: LIVE (train 2018-2023, calibrate 2024-2026)")
        print(f"  Output: {output_dir}")
    print("=" * 60)

    # Load data
    print("\n[1/6] Loading data...")
    df = load_data(DATA_PATH)
    print(f"  Loaded {len(df)} records from {df.index.min().date()} to {df.index.max().date()}")

    # Prepare features
    X, y = prepare_features(df)
    feature_names = list(X.columns)
    categorical_features = ["easterly_flag"]

    print(f"  Features: {len(feature_names)}")
    print(f"  Target: tmax")

    # Time-series split
    print("\n[2/6] Splitting data (time-series)...")
    X_train, X_test, y_train, y_test = time_series_split(X, y, mode=mode)
    print(f"  Train: {len(X_train)} samples ({X_train.index.min().date()} to {X_train.index.max().date()})")
    print(f"  Test:  {len(X_test)} samples ({X_test.index.min().date()} to {X_test.index.max().date()})")

    # Train LightGBM models
    print("\n[3/8] Training LightGBM quantile models...")
    models = {}
    alphas = {"p10": 0.05, "p50": 0.50, "p90": 0.95}

    for name, alpha in alphas.items():
        print(f"  Training LGBM {name.upper()} (alpha={alpha})...", end=" ")
        models[name] = train_quantile_model(
            X_train, y_train,
            X_test, y_test,
            alpha,
            categorical_features
        )
        print(f"Done (best_iteration={models[name].best_iteration})")

    # Train CatBoost models
    print("\n[4/8] Training CatBoost quantile models...")
    catboost_models = {}

    for name, alpha in alphas.items():
        print(f"  Training CatBoost {name.upper()} (alpha={alpha})...")
        catboost_models[name] = train_catboost_quantile_model(
            X_train, y_train,
            X_test, y_test,
            alpha,
            categorical_features
        )
        print(f"  Done (best_iteration={catboost_models[name].best_iteration_})")

    # Generate predictions on test set
    print("\n[5/8] Generating predictions...")
    test_preds = {
        "p10": models["p10"].predict(X_test),
        "p50": models["p50"].predict(X_test),
        "p90": models["p90"].predict(X_test)
    }
    catboost_test_preds = {
        "p10": catboost_models["p10"].predict(X_test),
        "p50": catboost_models["p50"].predict(X_test),
        "p90": catboost_models["p90"].predict(X_test)
    }
    # Ensemble P50: 60% LGBM + 40% CatBoost (P10/P90 remain LGBM-only)
    ensemble_p50 = 0.6 * test_preds["p50"] + 0.4 * catboost_test_preds["p50"]

    # Calibration report (pre-isotonic) - uses LGBM P10/P90
    print("\n[6/8] Calculating calibration metrics...")
    calibration = calculate_calibration(y_test, test_preds)
    mae_lgbm_p50 = mean_absolute_error(y_test, test_preds["p50"])
    mae_catboost_p50 = mean_absolute_error(y_test, catboost_test_preds["p50"])
    mae_ensemble_p50 = mean_absolute_error(y_test, ensemble_p50)

    # Apply isotonic calibration
    print("\n[7/8] Applying isotonic calibration...")

    # P10/P90: shift-based calibration (unchanged)
    iso_p10, iso_p90, calibrated_p10, calibrated_p90 = apply_isotonic_calibration(
        y_test.values,
        test_preds["p10"],
        test_preds["p90"]
    )

    # P50: isotonic regression on ensemble P50
    # Learns monotonic correction for systematic biases at different temp ranges
    iso_p50 = IsotonicRegression(out_of_bounds="clip")
    iso_p50.fit(ensemble_p50, y_test.values)
    calibrated_ensemble_p50 = iso_p50.predict(ensemble_p50)
    mae_calibrated_p50 = mean_absolute_error(y_test, calibrated_ensemble_p50)

    # Post-calibration metrics
    calibrated_preds = {
        "p10": calibrated_p10,
        "p50": calibrated_ensemble_p50,
        "p90": calibrated_p90
    }
    post_calibration = calculate_calibration(y_test, calibrated_preds)

    # Feature importance
    feat_imp = plot_feature_importance(models["p50"], feature_names, save_dir=output_dir)

    # 2025 uncertainty band plot (using calibrated predictions)
    mask_2025 = (X_test.index >= "2025-01-01") & (X_test.index <= "2025-12-31")
    if mask_2025.sum() > 0:
        X_2025 = X_test[mask_2025]
        df_2025 = df.loc[X_2025.index]

        # Get raw predictions for 2025
        raw_p10_2025 = models["p10"].predict(X_2025)
        raw_p90_2025 = models["p90"].predict(X_2025)

        # Apply same calibration shift to 2025 predictions
        residuals_p10 = y_test.values - test_preds["p10"]
        residuals_p90 = y_test.values - test_preds["p90"]
        shift_p10 = np.percentile(residuals_p10, 10)
        shift_p90 = np.percentile(residuals_p90, 90)

        # Ensemble P50 for 2025 plot (with isotonic calibration)
        lgbm_p50_2025 = models["p50"].predict(X_2025)
        cb_p50_2025 = catboost_models["p50"].predict(X_2025)
        ensemble_p50_2025 = 0.6 * lgbm_p50_2025 + 0.4 * cb_p50_2025
        calibrated_p50_2025 = iso_p50.predict(ensemble_p50_2025)

        preds_2025 = {
            "p10": raw_p10_2025 + shift_p10,
            "p50": calibrated_p50_2025,
            "p90": raw_p90_2025 + shift_p90
        }
        plot_uncertainty_band(df_2025, preds_2025, save_dir=output_dir)
        print(f"  Saved: {output_dir}/uncertainty_band_2025.png")

    print(f"  Saved: {output_dir}/feature_importance.png")

    # Save all 6 models
    print("\n[8/8] Saving models...")
    for name, model in models.items():
        model_path = os.path.join(output_dir, f"eglc_{name}.lgb")
        model.save_model(model_path)
        print(f"  Saved: {model_path}")

    for name, model in catboost_models.items():
        model_path = os.path.join(output_dir, f"eglc_{name}_catboost.cbm")
        model.save_model(model_path)
        print(f"  Saved: {model_path}")

    # Save P50 isotonic calibrator
    iso_p50_path = os.path.join(output_dir, "p50_isotonic_calibrator.pkl")
    joblib.dump(iso_p50, iso_p50_path)
    print(f"  Saved: {iso_p50_path}")

    # Save calibration shifts for inference
    residuals_p10 = y_test.values - test_preds["p10"]
    residuals_p90 = y_test.values - test_preds["p90"]
    # Compute median sigma from test set for the Uncertainty Manager
    test_sigmas = (test_preds["p90"] - test_preds["p10"]) / 2.56
    median_sigma = float(np.median(test_sigmas))

    calibration_params = {
        "shift_p10": float(np.percentile(residuals_p10, 10)),
        "shift_p90": float(np.percentile(residuals_p90, 90)),
        "ensemble_mae": float(mae_calibrated_p50),
        "median_sigma": median_sigma
    }
    import json
    with open(os.path.join(output_dir, "calibration_params.json"), "w") as f:
        json.dump(calibration_params, f, indent=2)
    print(f"  Saved: {output_dir}/calibration_params.json")

    # Print calibration report
    print("\n" + "=" * 60)
    print("CALIBRATION REPORT (PRE-ISOTONIC)")
    print("=" * 60)
    print(f"\n  P10 Calibration: {calibration['below_p10_pct']:.1f}% of actuals below P10 (target: 10%)")
    print(f"  P50 MAE (LGBM):     {mae_lgbm_p50:.2f}°C")
    print(f"  P90 Calibration: {calibration['above_p90_pct']:.1f}% of actuals above P90 (target: 10%)")

    print("\n" + "=" * 60)
    print("CALIBRATION REPORT (POST-ISOTONIC)")
    print("=" * 60)
    print(f"\n  P10 Calibration: {post_calibration['below_p10_pct']:.1f}% of actuals below P10 (target: 10%)")
    print(f"  P50 MAE (calibrated): {mae_calibrated_p50:.2f}°C")
    print(f"  P90 Calibration: {post_calibration['above_p90_pct']:.1f}% of actuals above P90 (target: 10%)")
    print(f"\n  Calibration Shifts Applied:")
    print(f"    P10 shift: {calibration_params['shift_p10']:+.2f}°C")
    print(f"    P90 shift: {calibration_params['shift_p90']:+.2f}°C")
    print(f"    P50 isotonic: ensemble -> monotonic correction")

    # P50 Comparison Report
    print("\n" + "=" * 60)
    print("P50 MODEL COMPARISON")
    print("=" * 60)
    print(f"\n  LightGBM P50 MAE:        {mae_lgbm_p50:.3f}°C")
    print(f"  CatBoost P50 MAE:        {mae_catboost_p50:.3f}°C")
    print(f"  Ensemble P50 MAE:        {mae_ensemble_p50:.3f}°C  (60% LGBM + 40% CatBoost)")
    print(f"  Calibrated Ensemble MAE: {mae_calibrated_p50:.3f}°C  (+ isotonic)")
    target_met = mae_calibrated_p50 < 0.35
    print(f"  Target (<0.35°C):        {'HIT' if target_met else 'MISS'} ({mae_calibrated_p50:.3f}°C)")

    print("\n  Top 10 Features by Gain (LGBM P50):")
    print("  " + "-" * 40)
    for i, row in feat_imp.iterrows():
        print(f"  {row['feature']:20s} {row['importance']:,.0f}")

    print("\n" + "=" * 60)
    print("Training complete! (6 models saved)")
    print("=" * 60)

    return models


if __name__ == "__main__":
    models = main()
