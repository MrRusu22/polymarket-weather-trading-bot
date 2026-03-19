"""
Dashboard chart creation functions for the EGLC HeatSeeker app.
"""
import plotly.graph_objects as go
import pandas as pd
import numpy as np

def create_microclimate_gauge(microclimate_data):
    """Create a gauge showing EGLC vs London divergence."""
    divergence = round(microclimate_data.get("divergence", 0), 1)
    thames_cooling = microclimate_data.get("thames_cooling", False)

    # Color based on divergence direction and magnitude
    if divergence <= -1:
        bar_color = "#06B6D4"       # Cold bias — cyan
        number_color = "#06B6D4"
    elif divergence >= 1:
        bar_color = "#EF4444"       # Warm bias — red
        number_color = "#EF4444"
    else:
        bar_color = "#3B82F6"       # Neutral — blue
        number_color = "#E0E0E0"

    if thames_cooling:
        bar_color = "#06B6D4"
        number_color = "#06B6D4"

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=divergence,
        number={
            "suffix": "°C", "valueformat": "+.1f",
            "font": {"size": 32, "color": number_color, "family": "DM Sans, sans-serif"}
        },
        gauge={
            "axis": {
                "range": [-3, 3], "tickwidth": 1,
                "tickvals": [-3, -2, -1, 0, 1, 2, 3],
                "ticktext": ["-3", "-2", "-1", "0", "+1", "+2", "+3"],
                "tickcolor": "rgba(160, 174, 192, 0.4)",
                "tickfont": {"color": "#718096", "size": 10}
            },
            "bar": {"color": bar_color, "thickness": 0.3},
            "bgcolor": "rgba(20, 24, 33, 0.6)",
            "borderwidth": 1,
            "bordercolor": "rgba(45, 55, 72, 0.5)",
            "steps": [
                {"range": [-3, -1.5], "color": "rgba(6, 182, 212, 0.15)"},
                {"range": [-1.5, -0.5], "color": "rgba(6, 182, 212, 0.07)"},
                {"range": [-0.5, 0.5], "color": "rgba(74, 85, 104, 0.1)"},
                {"range": [0.5, 1.5], "color": "rgba(239, 68, 68, 0.07)"},
                {"range": [1.5, 3], "color": "rgba(239, 68, 68, 0.15)"}
            ],
            "threshold": {
                "line": {"color": "rgba(160, 174, 192, 0.6)", "width": 1.5},
                "thickness": 0.8,
                "value": 0
            }
        }
    ))

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=180,
        margin=dict(l=30, r=30, t=30, b=10)
    )

    return fig

def create_fan_chart(predictions):
    """Create the uncertainty fan chart."""
    if not predictions:
        return None
    dates = [p["date"] for p in predictions]
    forecasts = [p["forecast"] for p in predictions]
    p10s = [p["p10"] for p in predictions]
    p50s = [p["p50"] for p in predictions]
    p90s = [p["p90"] for p in predictions]

    fig = go.Figure()

    # Outer band P10-P90
    fig.add_trace(go.Scatter(
        x=dates + dates[::-1],
        y=p90s + p10s[::-1],
        fill="toself",
        fillcolor="rgba(34, 211, 238, 0.12)",
        line=dict(color="rgba(34, 211, 238, 0.35)", width=1),
        name="P10-P90 Range",
        hovertemplate="<b>%{x|%a %b %d}</b><br>P90: %{y:.1f}°C<extra></extra>"
    ))

    # Inner band P25-P75
    p25s = [(p10 + p50) / 2 for p10, p50 in zip(p10s, p50s)]
    p75s = [(p50 + p90) / 2 for p50, p90 in zip(p50s, p90s)]
    fig.add_trace(go.Scatter(
        x=dates + dates[::-1],
        y=p75s + p25s[::-1],
        fill="toself",
        fillcolor="rgba(6, 182, 212, 0.18)",
        line=dict(color="rgba(0, 212, 170, 0)"),
        name="P25-P75 Range",
        hoverinfo="skip"
    ))

    # P50 glow
    fig.add_trace(go.Scatter(
        x=dates, y=p50s, mode="lines",
        line=dict(color="rgba(0, 212, 170, 0.15)", width=8),
        showlegend=False, hoverinfo="skip"
    ))
    # P50 main line
    fig.add_trace(go.Scatter(
        x=dates, y=p50s, mode="lines+markers",
        name="P50 (Model)",
        line=dict(color="#00D4AA", width=2.5),
        marker=dict(color="#00D4AA", size=7, line=dict(color="#1A1D24", width=1.5)),
        hovertemplate="<b>%{x|%a %b %d}</b><br>Model P50: %{y:.1f}°C<extra></extra>"
    ))

    # Raw forecast
    fig.add_trace(go.Scatter(
        x=dates, y=forecasts, mode="markers+lines",
        name="Open-Meteo Forecast",
        line=dict(color="#F59E0B", width=1.5, dash="dot"),
        marker=dict(color="#F59E0B", size=8, symbol="diamond",
                    line=dict(color="#1A1D24", width=1.5)),
        hovertemplate="<b>%{x|%a %b %d}</b><br>Forecast: %{y:.1f}°C<extra></extra>"
    ))

    fig.update_layout(
        xaxis=dict(
            gridcolor="rgba(45, 55, 72, 0.3)", color="#A0AEC0", showgrid=False,
            tickformat="%a %d",
            range=[dates[0] - pd.Timedelta(hours=6), dates[-1] + pd.Timedelta(hours=6)],
            constrain="domain"
        ),
        yaxis=dict(
            gridcolor="rgba(45, 55, 72, 0.3)", color="#A0AEC0",
            title="Temperature (°C)", zeroline=False
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(14, 17, 23, 0.8)",
        legend=dict(
            font=dict(color="#A0AEC0", size=10), bgcolor="rgba(0,0,0,0)",
            orientation="h", y=-0.18, x=0.5, xanchor="center"
        ),
        height=380,
        margin=dict(l=60, r=20, t=40, b=70),
        hovermode="x unified"
    )

    return fig


def create_pnl_chart(paper_data, initial_bankroll=1000.0):
    """Create P&L over time chart."""
    if not paper_data["history"]:
        return None

    history_df = pd.DataFrame(paper_data["history"])
    history_df["date"] = pd.to_datetime(history_df["date"], utc=True, format='ISO8601')

    # Deduplicate: only keep rows where the balance actually changed
    history_df = history_df.loc[
        history_df["balance"].shift(1).ne(history_df["balance"]) | (history_df.index == 0)
    ].reset_index(drop=True)

    if len(history_df) < 2:
        return None

    history_df["pnl"] = history_df["balance"] - initial_bankroll

    fig = go.Figure()

    # Determine if overall positive or negative
    final_pnl = history_df["pnl"].iloc[-1] if len(history_df) > 0 else 0
    line_color = "#10B981" if final_pnl >= 0 else "#EF4444"
    glow_color = "rgba(16, 185, 129, 0.15)" if final_pnl >= 0 else "rgba(239, 68, 68, 0.15)"
    fill_color = "rgba(16, 185, 129, 0.1)" if final_pnl >= 0 else "rgba(239, 68, 68, 0.1)"

    # Glow layer
    fig.add_trace(go.Scatter(
        x=history_df["date"], y=history_df["pnl"], mode="lines",
        line=dict(color=glow_color, width=8),
        hoverinfo="skip", showlegend=False
    ))

    # Main P&L line
    fig.add_trace(go.Scatter(
        x=history_df["date"], y=history_df["pnl"],
        mode="lines+markers", name="P&L",
        line=dict(color=line_color, width=2.5),
        marker=dict(
            color=["#10B981" if x >= 0 else "#EF4444" for x in history_df["pnl"]],
            size=6, line=dict(color="#1A1D24", width=1)
        ),
        fill="tozeroy", fillcolor=fill_color,
        hovertemplate="<b>%{x|%b %d}</b><br>P&L: $%{y:+,.2f}<extra></extra>"
    ))

    # Break-even line
    fig.add_hline(y=0, line_dash="dot", line_color="rgba(160, 174, 192, 0.4)", line_width=1,
                  annotation_text="Break-even", annotation_font_color="#A0AEC0",
                  annotation_font_size=10)

    fig.update_layout(
        xaxis=dict(gridcolor="rgba(45, 55, 72, 0.3)", color="#A0AEC0", showgrid=False),
        yaxis=dict(gridcolor="rgba(45, 55, 72, 0.3)", color="#A0AEC0",
                   title="P&L ($)", tickprefix="$"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(14, 17, 23, 0.8)",
        height=250, margin=dict(l=60, r=20, t=40, b=40),
        showlegend=False, hovermode="x"
    )

    return fig


def create_win_rate_gauge(win_rate):
    """Create a gauge chart for win rate."""
    if win_rate >= 55:
        value_color = "#10B981"
        status = "Strong"
    elif win_rate >= 50:
        value_color = "#00D4AA"
        status = "Profitable"
    elif win_rate >= 40:
        value_color = "#F59E0B"
        status = "Weak"
    else:
        value_color = "#EF4444"
        status = "Poor"

    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=win_rate,
        domain={"x": [0, 1], "y": [0, 1]},
        number={
            "suffix": "%",
            "font": {"color": value_color, "size": 36}
        },
        delta={
            "reference": 50, "relative": False, "valueformat": "+.1f",
            "increasing": {"color": "#10B981"}, "decreasing": {"color": "#EF4444"},
            "font": {"size": 14}
        },
        title={
            "text": f"Win Rate<br><span style='font-size:12px;color:#A0AEC0'>{status}</span>",
            "font": {"color": "#E0E0E0", "size": 14}
        },
        gauge={
            "axis": {
                "range": [0, 100], "tickcolor": "#4A5568", "tickwidth": 1,
                "tickvals": [0, 25, 50, 75, 100],
                "ticktext": ["0%", "25%", "50%", "75%", "100%"],
                "tickfont": {"color": "#A0AEC0", "size": 10}
            },
            "bar": {"color": value_color, "thickness": 0.75},
            "bgcolor": "rgba(26, 29, 36, 0.8)",
            "bordercolor": "#2D3748", "borderwidth": 1,
            "steps": [
                {"range": [0, 40], "color": "rgba(239, 68, 68, 0.15)"},
                {"range": [40, 50], "color": "rgba(245, 158, 11, 0.15)"},
                {"range": [50, 60], "color": "rgba(16, 185, 129, 0.12)"},
                {"range": [60, 100], "color": "rgba(16, 185, 129, 0.2)"}
            ],
            "threshold": {
                "line": {"color": "rgba(160, 174, 192, 0.6)", "width": 2},
                "thickness": 0.8, "value": 50
            }
        }
    ))

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        font={"color": "#E0E0E0"},
        height=200,
        margin=dict(l=30, r=30, t=50, b=20)
    )

    return fig


def create_probability_bar_chart(predictions, day_index=0):
    """Create a probability distribution bar chart for a specific day."""
    if not predictions or day_index >= len(predictions):
        return None

    pred = predictions[day_index]
    probs = pred["probs"]

    bins = list(probs.keys())
    values = [probs[b] * 100 for b in bins]

    max_idx = values.index(max(values))

    # Color gradient based on probability
    colors = []
    for i, v in enumerate(values):
        if i == max_idx:
            colors.append("#10B981")
        elif v > 25:
            colors.append("rgba(16, 185, 129, 0.8)")
        elif v > 15:
            colors.append("rgba(6, 182, 212, 0.7)")
        elif v > 8:
            colors.append("rgba(59, 130, 246, 0.65)")
        elif v > 3:
            colors.append("rgba(168, 85, 247, 0.6)")
        else:
            colors.append("rgba(107, 114, 128, 0.4)")

    fig = go.Figure(data=[
        go.Bar(
            x=bins, y=values,
            marker_color=colors,
            text=[f"{v:.1f}%" for v in values],
            textposition="outside",
            textfont=dict(color="#A0AEC0", size=10),
            hovertemplate="<b>%{x}</b><br>Probability: %{y:.1f}%<extra></extra>"
        )
    ])

    day_label = "Today" if day_index == 0 else "Tomorrow" if day_index == 1 else f"Day +{day_index}"
    sigma = (pred['p90'] - pred['p10']) / 2.56
    p50 = pred["p50"]

    fig.update_layout(
        title=dict(text=f"{day_label}'s Distribution", font=dict(color="#E0E0E0", size=14)),
        xaxis=dict(gridcolor="rgba(45, 55, 72, 0.3)", color="#A0AEC0", showgrid=False),
        yaxis=dict(gridcolor="rgba(45, 55, 72, 0.3)", color="#A0AEC0",
                   title="Probability (%)", ticksuffix="%",
                   range=[0, max(values) * 1.25]),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(14, 17, 23, 0.8)",
        height=300, margin=dict(l=50, r=20, t=50, b=40),
        showlegend=False
    )

    # P50 / sigma annotation
    fig.add_annotation(
        x=0.5, y=1.08, xref="paper", yref="paper",
        text=f"P50: {p50:.1f}°C  |  σ: {sigma:.2f}°C",
        showarrow=False, font=dict(color="#A0AEC0", size=11),
        bgcolor="rgba(26, 29, 36, 0.8)", bordercolor="#2D3748",
        borderwidth=1, borderpad=5
    )

    return fig


def create_model_vs_actual_chart(paper_data):
    """Create chart comparing model predictions to actual outcomes."""
    resolved = [
        t for t in paper_data.get("trades", [])
        if t.get("status") in ["WIN", "LOSS"]
        and t.get("actual_temp") is not None
        and t.get("model_p50") is not None
    ]
    resolved.sort(key=lambda t: t["target_date"])

    if len(resolved) < 2:
        return None

    # Aggregate by date: average model_p50, actual_temp is the same for all trades on a date
    from collections import OrderedDict
    date_predicted = OrderedDict()
    date_actual = OrderedDict()
    for t in resolved:
        d = t["target_date"]
        date_predicted.setdefault(d, []).append(t["model_p50"])
        date_actual[d] = t["actual_temp"]

    dates = list(date_predicted.keys())
    predicted = [np.mean(date_predicted[d]) for d in dates]
    actual = [date_actual[d] for d in dates]

    pred_arr = np.array(predicted)
    act_arr = np.array(actual)
    mae = np.mean(np.abs(pred_arr - act_arr))
    rmse = np.sqrt(np.mean((pred_arr - act_arr) ** 2))
    mae_color = "#10B981" if mae < 1.0 else "#F59E0B" if mae < 1.5 else "#EF4444"

    fig = go.Figure()

    # Predicted line (drawn first so fill goes toward actual)
    fig.add_trace(go.Scatter(
        x=dates, y=predicted, mode="lines+markers", name="Model P50",
        line=dict(color="#3B82F6", width=2, dash="dash"),
        marker=dict(size=5, color="#3B82F6", symbol="diamond",
                    line=dict(color="#1A1D24", width=1)),
        hovertemplate="<b>%{x}</b><br>Predicted: %{y:.1f}°C<extra></extra>"
    ))

    # Actual line with error shading toward predicted
    fig.add_trace(go.Scatter(
        x=dates, y=actual, mode="lines+markers", name="Actual",
        line=dict(color="#10B981", width=2.5),
        marker=dict(size=6, color="#10B981", line=dict(color="#1A1D24", width=1.5)),
        fill="tonexty", fillcolor="rgba(59, 130, 246, 0.08)",
        hovertemplate="<b>%{x}</b><br>Actual: %{y:.1f}°C<extra></extra>"
    ))

    fig.update_layout(
        xaxis=dict(gridcolor="rgba(45, 55, 72, 0.3)", color="#A0AEC0", showgrid=False),
        yaxis=dict(gridcolor="rgba(45, 55, 72, 0.3)", color="#A0AEC0",
                   title="Temperature (°C)"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(14, 17, 23, 0.8)",
        legend=dict(
            font=dict(color="#A0AEC0", size=10), bgcolor="rgba(0,0,0,0)",
            orientation="h", y=1.02, x=0.5, xanchor="center", yanchor="bottom"
        ),
        height=250, margin=dict(l=60, r=20, t=40, b=40),
        hovermode="x"
    )

    # MAE + RMSE annotation
    fig.add_annotation(
        x=0.01, y=0.98, xref="paper", yref="paper",
        text=f"MAE: {mae:.2f}°C  |  RMSE: {rmse:.2f}°C",
        showarrow=False,
        font=dict(color=mae_color, size=10),
        bgcolor="rgba(26, 29, 36, 0.8)", bordercolor="#2D3748",
        borderwidth=1, borderpad=4, xanchor="left", yanchor="top"
    )

    return fig


def create_feature_importance_chart(models, df, target_date=None):
    """Create a feature importance chart showing top weather variables."""
    try:
        p50_model = models.get("p50")
        if p50_model is None:
            return None

        feature_names = [
            "Min Temp", "Lag1 Max", "Roll3 Max", "Pressure Δ", "Sun/Wind",
            "Precipitation", "Wind Dir", "Wind Speed", "Pressure", "Sunshine",
            "Day Sin", "Day Cos", "Cloud Cover", "Synthetic", "Wind Sin",
            "Wind Cos", "Easterly", "Thames Proxy", "Dewpoint", "Visibility",
            "Shortwave Rad", "Direct Irradiance", "Pres. Velocity",
            "Spatial Bias", "Surface Pressure"
        ]

        importance = p50_model.feature_importance(importance_type='gain')

        imp_df = pd.DataFrame({
            'feature': feature_names[:len(importance)],
            'importance': importance
        }).sort_values('importance', ascending=True).tail(10)

        total = imp_df['importance'].sum()
        imp_df['importance_pct'] = (imp_df['importance'] / total * 100) if total > 0 else 0

        max_imp = imp_df['importance_pct'].max()
        colors = []
        for val in imp_df['importance_pct']:
            ratio = val / max_imp if max_imp > 0 else 0
            if ratio > 0.7:
                colors.append("#10B981")
            elif ratio > 0.4:
                colors.append("#00D4AA")
            else:
                colors.append("#3B82F6")

        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=imp_df['importance_pct'], y=imp_df['feature'],
            orientation='h', marker_color=colors,
            text=[f"{v:.1f}%" for v in imp_df['importance_pct']],
            textposition='outside', textfont=dict(color="#A0AEC0", size=10),
            hovertemplate="<b>%{y}</b><br>Importance: %{x:.1f}%<extra></extra>"
        ))

        fig.update_layout(
            xaxis=dict(gridcolor="rgba(45, 55, 72, 0.3)", color="#A0AEC0",
                       title="Relative Importance (%)", ticksuffix="%",
                       range=[0, max(imp_df['importance_pct']) * 1.3]),
            yaxis=dict(color="#E0E0E0"),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(14, 17, 23, 0.8)",
            height=320, margin=dict(l=100, r=60, t=40, b=40),
            showlegend=False
        )

        return fig

    except Exception as e:
        print(f"Feature importance error: {e}")
        return None


# ============================================================
# BACKTESTER CHARTS
# ============================================================

def create_backtest_equity_curve(daily_bankroll: list, initial_bankroll: float = 100.0):
    """Equity curve showing bankroll growth over time."""
    if not daily_bankroll or len(daily_bankroll) < 2:
        return None

    dates = [entry["date"] for entry in daily_bankroll]
    balances = [entry["bankroll"] for entry in daily_bankroll]

    fig = go.Figure()

    # Glow layer
    fig.add_trace(go.Scatter(
        x=dates, y=balances, mode="lines",
        line=dict(color="rgba(0, 212, 170, 0.15)", width=8),
        showlegend=False, hoverinfo="skip"
    ))
    # Main line
    fig.add_trace(go.Scatter(
        x=dates, y=balances, mode="lines",
        line=dict(color="#00D4AA", width=2.5),
        name="Bankroll",
        hovertemplate="<b>%{x}</b><br>$%{y:,.2f}<extra></extra>"
    ))
    # Break-even line
    fig.add_hline(
        y=initial_bankroll, line_dash="dot",
        line_color="rgba(160, 174, 192, 0.4)", line_width=1,
        annotation_text=f"Start ${initial_bankroll:,.0f}",
        annotation_font_color="#A0AEC0", annotation_font_size=10
    )

    fig.update_layout(
        title=dict(text="Equity Curve", font=dict(color="#E0E0E0", size=14)),
        xaxis=dict(gridcolor="rgba(45, 55, 72, 0.3)", color="#A0AEC0", showgrid=False),
        yaxis=dict(gridcolor="rgba(45, 55, 72, 0.3)", color="#A0AEC0", title="Bankroll ($)",
                   tickprefix="$", tickformat=","),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(14, 17, 23, 0.8)",
        height=380, margin=dict(l=60, r=20, t=40, b=40),
        showlegend=False
    )
    return fig


def create_backtest_drawdown_chart(daily_bankroll: list):
    """Drawdown chart showing peak-to-trough declines over time."""
    if not daily_bankroll or len(daily_bankroll) < 2:
        return None

    dates = [entry["date"] for entry in daily_bankroll]
    balances = [entry["bankroll"] for entry in daily_bankroll]

    peak = balances[0]
    drawdowns = []
    for b in balances:
        peak = max(peak, b)
        dd = ((b - peak) / peak) * 100 if peak > 0 else 0
        drawdowns.append(dd)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=dates, y=drawdowns, mode="lines",
        fill="tozeroy", fillcolor="rgba(239, 68, 68, 0.15)",
        line=dict(color="#EF4444", width=1.5),
        name="Drawdown",
        hovertemplate="<b>%{x}</b><br>%{y:.1f}%<extra></extra>"
    ))

    fig.update_layout(
        title=dict(text="Drawdown", font=dict(color="#E0E0E0", size=14)),
        xaxis=dict(gridcolor="rgba(45, 55, 72, 0.3)", color="#A0AEC0", showgrid=False),
        yaxis=dict(gridcolor="rgba(45, 55, 72, 0.3)", color="#A0AEC0", title="Drawdown (%)",
                   ticksuffix="%"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(14, 17, 23, 0.8)",
        height=280, margin=dict(l=60, r=20, t=40, b=40),
        showlegend=False
    )
    return fig


def create_backtest_monthly_pnl(trades: list):
    """Monthly P&L bar chart."""
    if not trades:
        return None

    df = pd.DataFrame(trades)
    df["month"] = pd.to_datetime(df["date"]).dt.to_period("M").astype(str)
    monthly = df.groupby("month")["pnl"].sum().reset_index()

    colors = ["#10B981" if v >= 0 else "#EF4444" for v in monthly["pnl"]]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=monthly["month"], y=monthly["pnl"],
        marker_color=colors,
        hovertemplate="<b>%{x}</b><br>$%{y:+,.2f}<extra></extra>"
    ))

    fig.update_layout(
        title=dict(text="Monthly P&L", font=dict(color="#E0E0E0", size=14)),
        xaxis=dict(gridcolor="rgba(45, 55, 72, 0.3)", color="#A0AEC0", showgrid=False),
        yaxis=dict(gridcolor="rgba(45, 55, 72, 0.3)", color="#A0AEC0",
                   tickprefix="$", tickformat=","),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(14, 17, 23, 0.8)",
        height=320, margin=dict(l=60, r=20, t=40, b=40),
        showlegend=False
    )
    return fig


def create_backtest_trade_scatter(trades: list):
    """Scatter plot: Edge (%) vs P&L ($), colored by win/loss."""
    if not trades:
        return None

    df = pd.DataFrame(trades)
    wins = df[df["result"] == "WIN"]
    losses = df[df["result"] == "LOSS"]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=wins["edge"] * 100, y=wins["pnl"],
        mode="markers", name="WIN",
        marker=dict(color="#10B981", size=9, opacity=0.8,
                    line=dict(width=1, color="rgba(16, 185, 129, 0.3)")),
        hovertemplate="<b>%{text}</b><br>Edge: %{x:.1f}%<br>P&L: $%{y:+,.2f}<extra></extra>",
        text=wins["bin"]
    ))
    fig.add_trace(go.Scatter(
        x=losses["edge"] * 100, y=losses["pnl"],
        mode="markers", name="LOSS",
        marker=dict(color="#EF4444", size=9, opacity=0.8, symbol="x",
                    line=dict(width=1, color="rgba(239, 68, 68, 0.3)")),
        hovertemplate="<b>%{text}</b><br>Edge: %{x:.1f}%<br>P&L: $%{y:+,.2f}<extra></extra>",
        text=losses["bin"]
    ))
    fig.add_hline(y=0, line_dash="dot", line_color="rgba(160, 174, 192, 0.4)", line_width=1)

    fig.update_layout(
        title=dict(text="Edge vs Outcome", font=dict(color="#E0E0E0", size=14)),
        xaxis=dict(gridcolor="rgba(45, 55, 72, 0.3)", color="#A0AEC0", title="Edge (%)",
                   ticksuffix="%"),
        yaxis=dict(gridcolor="rgba(45, 55, 72, 0.3)", color="#A0AEC0", title="P&L ($)",
                   tickprefix="$", tickformat=","),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(14, 17, 23, 0.8)",
        height=350, margin=dict(l=60, r=20, t=40, b=40),
        legend=dict(font=dict(color="#A0AEC0"), bgcolor="rgba(0,0,0,0)")
    )
    return fig


def create_backtest_pnl_distribution(trades: list):
    """Histogram of trade P&L values."""
    if not trades:
        return None

    pnls = [t["pnl"] for t in trades]
    wins_pnl = [p for p in pnls if p >= 0]
    losses_pnl = [p for p in pnls if p < 0]

    fig = go.Figure()
    if losses_pnl:
        fig.add_trace(go.Histogram(
            x=losses_pnl, name="Losses",
            marker_color="rgba(239, 68, 68, 0.7)",
            nbinsx=20, hovertemplate="$%{x:,.0f}<br>Count: %{y}<extra></extra>"
        ))
    if wins_pnl:
        fig.add_trace(go.Histogram(
            x=wins_pnl, name="Wins",
            marker_color="rgba(16, 185, 129, 0.7)",
            nbinsx=20, hovertemplate="$%{x:,.0f}<br>Count: %{y}<extra></extra>"
        ))

    fig.update_layout(
        title=dict(text="P&L Distribution", font=dict(color="#E0E0E0", size=14)),
        xaxis=dict(gridcolor="rgba(45, 55, 72, 0.3)", color="#A0AEC0", title="P&L ($)",
                   tickprefix="$"),
        yaxis=dict(gridcolor="rgba(45, 55, 72, 0.3)", color="#A0AEC0", title="Count"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(14, 17, 23, 0.8)",
        height=320, margin=dict(l=60, r=20, t=40, b=40),
        barmode="overlay",
        legend=dict(font=dict(color="#A0AEC0"), bgcolor="rgba(0,0,0,0)")
    )
    return fig


def create_backtest_monthly_winrate(trades: list):
    """Monthly win rate bar chart with trade counts."""
    if not trades:
        return None

    df = pd.DataFrame(trades)
    df["month"] = pd.to_datetime(df["date"]).dt.to_period("M").astype(str)
    monthly = df.groupby("month").agg(
        wins=("result", lambda x: (x == "WIN").sum()),
        total=("result", "count")
    ).reset_index()
    monthly["win_rate"] = (monthly["wins"] / monthly["total"] * 100).round(1)

    colors = ["#10B981" if wr >= 50 else "#F59E0B" if wr >= 40 else "#EF4444"
              for wr in monthly["win_rate"]]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=monthly["month"], y=monthly["win_rate"],
        marker_color=colors,
        text=[f"{wr:.0f}% ({w}/{t})" for wr, w, t in
              zip(monthly["win_rate"], monthly["wins"], monthly["total"])],
        textposition="outside", textfont=dict(color="#A0AEC0", size=10),
        hovertemplate="<b>%{x}</b><br>Win Rate: %{y:.1f}%<extra></extra>"
    ))
    fig.add_hline(y=50, line_dash="dot", line_color="rgba(160, 174, 192, 0.4)", line_width=1)

    fig.update_layout(
        title=dict(text="Monthly Win Rate", font=dict(color="#E0E0E0", size=14)),
        xaxis=dict(gridcolor="rgba(45, 55, 72, 0.3)", color="#A0AEC0", showgrid=False),
        yaxis=dict(gridcolor="rgba(45, 55, 72, 0.3)", color="#A0AEC0",
                   title="Win Rate (%)", ticksuffix="%", range=[0, 110]),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(14, 17, 23, 0.8)",
        height=320, margin=dict(l=60, r=20, t=40, b=60),
        showlegend=False
    )
    return fig


def create_backtest_cumulative_trades(trades: list):
    """Cumulative P&L per trade (trade-by-trade equity curve)."""
    if not trades:
        return None

    cum_pnl = []
    running = 0
    for t in trades:
        running += t["pnl"]
        cum_pnl.append(running)

    trade_nums = list(range(1, len(trades) + 1))
    colors = ["#10B981" if t["result"] == "WIN" else "#EF4444" for t in trades]
    bins = [t["bin"] for t in trades]

    fig = go.Figure()
    # Glow
    fig.add_trace(go.Scatter(
        x=trade_nums, y=cum_pnl, mode="lines",
        line=dict(color="rgba(0, 212, 170, 0.12)", width=8),
        showlegend=False, hoverinfo="skip"
    ))
    # Main line
    fig.add_trace(go.Scatter(
        x=trade_nums, y=cum_pnl, mode="lines",
        line=dict(color="#00D4AA", width=2),
        name="Cumulative P&L", showlegend=False,
        hovertemplate="Trade #%{x}<br>Cum P&L: $%{y:+,.2f}<extra></extra>"
    ))
    # Win/loss markers
    fig.add_trace(go.Scatter(
        x=trade_nums, y=cum_pnl, mode="markers",
        marker=dict(color=colors, size=6, line=dict(width=0.5, color="#1A1D24")),
        text=bins, showlegend=False,
        hovertemplate="<b>Trade #%{x}</b><br>%{text}<br>Cum P&L: $%{y:+,.2f}<extra></extra>"
    ))
    fig.add_hline(y=0, line_dash="dot", line_color="rgba(160, 174, 192, 0.4)", line_width=1)

    fig.update_layout(
        title=dict(text="Trade-by-Trade P&L", font=dict(color="#E0E0E0", size=14)),
        xaxis=dict(gridcolor="rgba(45, 55, 72, 0.3)", color="#A0AEC0", title="Trade #"),
        yaxis=dict(gridcolor="rgba(45, 55, 72, 0.3)", color="#A0AEC0",
                   title="Cumulative P&L ($)", tickprefix="$", tickformat=","),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(14, 17, 23, 0.8)",
        height=350, margin=dict(l=60, r=20, t=40, b=40),
        showlegend=False
    )
    return fig


def create_probability_history_chart(history_snapshots: list, trade_entries: list = None,
                                     edge_threshold: float = 15.0):
    """Create a time-series chart of model_prob vs market_price for a specific bin.

    The area between the two lines is filled green where edge > threshold,
    and red where edge <= threshold.

    Args:
        history_snapshots: List of {"ts", "model_prob", "market_price"} dicts.
        trade_entries: List of {"timestamp", "market_price", "trade_type"} for trade markers.
        edge_threshold: Edge threshold in percentage points (e.g. 15.0 for 15%).
    """
    if not history_snapshots:
        return None

    from datetime import datetime as dt

    # Parse timestamps to datetime objects for reliable Plotly rendering
    def parse_ts(ts_str):
        try:
            return dt.fromisoformat(ts_str)
        except Exception:
            return ts_str

    timestamps = [parse_ts(s["ts"]) for s in history_snapshots]
    model_probs = [s["model_prob"] * 100 for s in history_snapshots]
    market_prices = [s["market_price"] * 100 for s in history_snapshots]

    fig = go.Figure()

    # ── Edge fill between Model Prob and Market Price ──
    # Each contiguous run of green/red becomes its own closed polygon.
    if len(timestamps) >= 2:
        segments = []  # list of ("green"|"red", x_list, model_list, market_list)

        def _interp_ts(t0, t1, frac):
            """Linearly interpolate between two datetime timestamps."""
            try:
                return t0 + (t1 - t0) * frac
            except Exception:
                return t0

        # Determine initial color
        edge0 = model_probs[0] - market_prices[0]
        cur_color = "green" if edge0 > edge_threshold else "red"
        cur_x = [timestamps[0]]
        cur_model = [model_probs[0]]
        cur_market = [market_prices[0]]

        for i in range(1, len(timestamps)):
            t_prev, t_cur = timestamps[i - 1], timestamps[i]
            m_prev, m_cur = model_probs[i - 1], model_probs[i]
            p_prev, p_cur = market_prices[i - 1], market_prices[i]
            edge_prev = m_prev - p_prev
            edge_cur = m_cur - p_cur

            color_cur = "green" if edge_cur > edge_threshold else "red"

            if color_cur == cur_color:
                # Same color — extend the current run
                cur_x.append(t_cur)
                cur_model.append(m_cur)
                cur_market.append(p_cur)
            else:
                # Color changed — find crossover point
                denom = (edge_cur - edge_prev)
                frac = (edge_threshold - edge_prev) / denom if abs(denom) > 1e-9 else 0.5
                frac = max(0.0, min(1.0, frac))

                t_cross = _interp_ts(t_prev, t_cur, frac)
                m_cross = m_prev + (m_cur - m_prev) * frac
                p_cross = p_prev + (p_cur - p_prev) * frac

                # Close the current segment at the crossover
                cur_x.append(t_cross)
                cur_model.append(m_cross)
                cur_market.append(p_cross)
                segments.append((cur_color, cur_x, cur_model, cur_market))

                # Start a new segment from the crossover
                cur_color = color_cur
                cur_x = [t_cross, t_cur]
                cur_model = [m_cross, m_cur]
                cur_market = [p_cross, p_cur]

        # Flush the last segment
        if len(cur_x) >= 2:
            segments.append((cur_color, cur_x, cur_model, cur_market))

        # Draw each segment as its own closed polygon
        for seg_color, seg_x, seg_model, seg_market in segments:
            fill_rgba = ("rgba(16, 185, 129, 0.18)" if seg_color == "green"
                         else "rgba(239, 68, 68, 0.18)")
            # Polygon: forward along model line, backward along market line
            fig.add_trace(go.Scatter(
                x=seg_x + seg_x[::-1],
                y=seg_model + seg_market[::-1],
                fill="toself",
                fillcolor=fill_rgba,
                line=dict(width=0, color="rgba(0,0,0,0)"),
                marker=dict(size=0, opacity=0),
                showlegend=False, hoverinfo="skip"
            ))

    # Model probability — thin solid line
    fig.add_trace(go.Scatter(
        x=timestamps, y=model_probs, mode="lines",
        name="Model Prob",
        line=dict(color="#00D4AA", width=1.5),
        hovertemplate="<b>%{x|%b %d %H:%M}</b><br>Model: %{y:.1f}%<extra></extra>"
    ))

    # Market price — thin solid line
    fig.add_trace(go.Scatter(
        x=timestamps, y=market_prices, mode="lines",
        name="Market Price",
        line=dict(color="#3B82F6", width=1.5),
        hovertemplate="<b>%{x|%b %d %H:%M}</b><br>Market: %{y:.1f}%<extra></extra>"
    ))

    # Trade entry markers
    if trade_entries:
        trade_ts = [parse_ts(t["timestamp"]) for t in trade_entries]
        trade_prices = [t["market_price"] * 100 for t in trade_entries]
        trade_labels = [t.get("trade_type", "BUY") for t in trade_entries]

        fig.add_trace(go.Scatter(
            x=trade_ts, y=trade_prices, mode="markers",
            name="Trade Entry",
            marker=dict(color="#F59E0B", size=8, symbol="diamond",
                        line=dict(color="#1A1D24", width=1)),
            hovertemplate="<b>%{text}</b><br>%{x|%b %d %H:%M}<br>Entry: %{y:.1f}%<extra></extra>",
            text=trade_labels
        ))

    y_min = min(min(model_probs), min(market_prices))
    y_max = max(max(model_probs), max(market_prices))
    y_pad = max((y_max - y_min) * 0.15, 2)

    fig.update_layout(
        xaxis=dict(gridcolor="rgba(45, 55, 72, 0.3)", color="#A0AEC0", showgrid=False,
                   tickformat="%b %d\n%H:%M"),
        yaxis=dict(gridcolor="rgba(45, 55, 72, 0.3)", color="#A0AEC0",
                   title="Probability (%)", ticksuffix="%",
                   range=[max(0, y_min - y_pad), y_max + y_pad]),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(14, 17, 23, 0.8)",
        legend=dict(font=dict(color="#A0AEC0", size=10), bgcolor="rgba(0,0,0,0)",
                    orientation="h", y=-0.15, x=0.5, xanchor="center"),
        height=260, margin=dict(l=50, r=20, t=10, b=40),
        hovermode="x unified"
    )
    return fig
