"""
EGLC HeatSeeker - Inference Health Check
Validates that the full ensemble + isotonic pipeline is working correctly.
"""

import sys
import os
import json
import numpy as np
import pandas as pd

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

MODEL_DIR = os.path.join(PROJECT_ROOT, "models")


def main():
    print("=" * 60)
    print("EGLC SNIPER - INFERENCE HEALTH CHECK")
    print("=" * 60)

    # --- Step 1: Load all models ---
    print("\n[1/4] Loading models...")
    import lightgbm as lgb
    from catboost import CatBoostRegressor
    import joblib

    models = {}
    errors = []

    # LGBM
    for q in ["p10", "p50", "p90"]:
        path = os.path.join(MODEL_DIR, f"eglc_{q}.lgb")
        if os.path.exists(path):
            models[q] = lgb.Booster(model_file=path)
            print(f"  [OK] LGBM {q.upper()}")
        else:
            errors.append(f"MISSING: {path}")
            print(f"  [FAIL] LGBM {q.upper()} - file not found")

    # CatBoost
    for q in ["p10", "p50", "p90"]:
        path = os.path.join(MODEL_DIR, f"eglc_{q}_catboost.cbm")
        if os.path.exists(path):
            models[f"catboost_{q}"] = CatBoostRegressor().load_model(path)
            print(f"  [OK] CatBoost {q.upper()}")
        else:
            models[f"catboost_{q}"] = None
            print(f"  [WARN] CatBoost {q.upper()} - not found (will use LGBM-only)")

    # Isotonic calibrator
    iso_path = os.path.join(MODEL_DIR, "p50_isotonic_calibrator.pkl")
    if os.path.exists(iso_path):
        models["iso_p50"] = joblib.load(iso_path)
        print(f"  [OK] P50 Isotonic Calibrator")
    else:
        models["iso_p50"] = None
        errors.append(f"MISSING: {iso_path}")
        print(f"  [FAIL] P50 Isotonic Calibrator - not found")

    # Calibration params
    cal_path = os.path.join(MODEL_DIR, "calibration_params.json")
    if os.path.exists(cal_path):
        with open(cal_path) as f:
            calibration = json.load(f)
        print(f"  [OK] Calibration params (shift_p10={calibration.get('shift_p10', 'N/A')}, "
              f"shift_p90={calibration.get('shift_p90', 'N/A')}, "
              f"ensemble_mae={calibration.get('ensemble_mae', 'N/A')})")
    else:
        calibration = {}
        errors.append(f"MISSING: {cal_path}")
        print(f"  [FAIL] Calibration params - not found")

    if errors:
        print(f"\n  ERRORS: {len(errors)} critical file(s) missing")
        for e in errors:
            print(f"    - {e}")
        return 1

    # --- Step 2: Build dummy feature row ---
    print("\n[2/4] Building dummy feature row (realistic winter values)...")

    # 25 features matching get_feature_columns() order
    feature_names = [
        "tmin", "lag1_tmax", "roll3_tmax", "pres_delta", "sun_wind",
        "prcp", "wdir", "wspd", "pres", "tsun", "day_sin", "day_cos",
        "cloud_cover", "is_synthetic", "wdir_sin", "wdir_cos",
        "easterly_flag", "thames_temp_proxy", "dewpoint", "vis_proxy",
        "shortwave_radiation_sum", "direct_normal_irradiance",
        "pressure_velocity", "spatial_bias", "surface_pressure"
    ]

    # Realistic January London values
    dummy_values = {
        "tmin": 3.0,
        "lag1_tmax": 8.5,
        "roll3_tmax": 8.2,
        "pres_delta": 2.0,
        "sun_wind": 1.5,
        "prcp": 0.5,
        "wdir": 220.0,
        "wspd": 15.0,
        "pres": 1018.0,
        "tsun": 2.5,
        "day_sin": -0.052,
        "day_cos": 0.999,
        "cloud_cover": 75.0,
        "is_synthetic": 0,
        "wdir_sin": -0.643,
        "wdir_cos": -0.766,
        "easterly_flag": 0,
        "thames_temp_proxy": 4.2,
        "dewpoint": 2.5,
        "vis_proxy": 6.0,
        "shortwave_radiation_sum": 1.8,
        "direct_normal_irradiance": 120.0,
        "pressure_velocity": -1.5,
        "spatial_bias": -0.3,
        "surface_pressure": 1015.0,
    }

    X = np.array([[dummy_values[f] for f in feature_names]])
    X_df = pd.DataFrame([dummy_values], columns=feature_names)
    print(f"  Features: {len(feature_names)}")
    print(f"  Shape: {X.shape}")

    # --- Step 3: Run full prediction pipeline ---
    print("\n[3/4] Running prediction pipeline...")

    # P10 / P90 (LGBM + shift)
    p10_raw = models["p10"].predict(X)[0]
    p90_raw = models["p90"].predict(X)[0]
    p10 = p10_raw + calibration.get("shift_p10", 0)
    p90 = p90_raw + calibration.get("shift_p90", 0)

    # LGBM P50
    lgbm_p50 = models["p50"].predict(X)[0]

    # CatBoost P50 (needs DataFrame for cat_features)
    if models.get("catboost_p50") is not None:
        cb_p50 = models["catboost_p50"].predict(X_df)[0]
        ensemble_p50 = 0.6 * lgbm_p50 + 0.4 * cb_p50
        has_catboost = True
    else:
        cb_p50 = None
        ensemble_p50 = lgbm_p50
        has_catboost = False

    # Isotonic correction
    if models.get("iso_p50") is not None:
        corrected_p50 = float(models["iso_p50"].predict([ensemble_p50])[0])
        has_isotonic = True
    else:
        corrected_p50 = ensemble_p50
        has_isotonic = False

    # --- Step 4: Print results ---
    print("\n[4/4] Results")
    print()
    print("  " + "-" * 50)
    print(f"  {'Component':<30} {'Value':>10}")
    print("  " + "-" * 50)
    print(f"  {'P10 (LGBM raw)':<30} {p10_raw:>10.3f}")
    print(f"  {'P10 (+ shift)':<30} {p10:>10.3f}")
    print(f"  {'P90 (LGBM raw)':<30} {p90_raw:>10.3f}")
    print(f"  {'P90 (+ shift)':<30} {p90:>10.3f}")
    print("  " + "-" * 50)
    print(f"  {'LGBM P50':<30} {lgbm_p50:>10.3f}")
    if has_catboost:
        print(f"  {'CatBoost P50':<30} {cb_p50:>10.3f}")
        print(f"  {'Ensemble P50 (60/40)':<30} {ensemble_p50:>10.3f}")
    else:
        print(f"  {'CatBoost P50':<30} {'N/A':>10}")
        print(f"  {'Ensemble P50 (LGBM only)':<30} {ensemble_p50:>10.3f}")
    print(f"  {'Isotonic Corrected P50':<30} {corrected_p50:>10.3f}")
    print("  " + "-" * 50)

    # Calibration delta
    delta = abs(corrected_p50 - ensemble_p50)
    print(f"\n  Isotonic delta: {delta:.4f}")

    # Sigma
    sigma = (p90 - p10) / 2.56
    print(f"  Sigma (P90-P10)/2.56: {sigma:.3f}")
    print(f"  Ensemble MAE (from training): {calibration.get('ensemble_mae', 'N/A')}")

    # --- Warnings ---
    print("\n" + "=" * 60)
    all_ok = True

    if delta == 0.0 and has_isotonic:
        print("  WARNING: CALIBRATION_NOT_APPLIED")
        print("  Isotonic corrected == raw ensemble. Check calibrator.")
        all_ok = False

    if not has_catboost:
        print("  WARNING: CATBOOST_NOT_LOADED")
        print("  Running in LGBM-only mode.")
        all_ok = False

    if not has_isotonic:
        print("  WARNING: ISOTONIC_NOT_LOADED")
        print("  P50 is not isotonic-calibrated.")
        all_ok = False

    shift_p10 = calibration.get("shift_p10", 0)
    shift_p90 = calibration.get("shift_p90", 0)
    if shift_p10 == 0 and shift_p90 == 0:
        print("  WARNING: ZERO_CALIBRATION_SHIFTS")
        print("  P10/P90 shifts are both 0. Calibration may not have run.")
        all_ok = False

    if calibration.get("ensemble_mae") is None:
        print("  WARNING: ENSEMBLE_MAE_MISSING")
        print("  calibration_params.json does not contain ensemble_mae.")
        all_ok = False

    if all_ok:
        print("  ALL CHECKS PASSED")

    print("=" * 60)
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
