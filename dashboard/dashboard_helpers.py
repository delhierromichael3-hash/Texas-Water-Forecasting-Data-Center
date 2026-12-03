"""Dashboard display functions. Inputs: committed clean data and saved results.

Outputs: interactive figures and HTML tables used by index.qmd.
Rendering never fits or selects a forecasting model.
"""
from pathlib import Path
from html import escape
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from IPython.display import HTML

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "output" / "tables"
MODELS = ["Month dummies + AR1", "AR1 + seasonal AR1", "Adjusted SARIMA",
          "ETSX(A,A,A) + controls", "ETS(A,A,A), unadjusted",
          "Regression + seasonal-naive errors", "Seasonal naive, unadjusted"]
LABELS = dict(zip(MODELS, ["Month dummies + AR(1)", "AR(1) + seasonal AR(1)",
    "Seasonally differenced SARIMAX", "ETSX(A,A,A), with controls",
    "ETS(A,A,A), unadjusted", "Regression + seasonal-naive errors",
    "Seasonal naive, unadjusted"]))
COLORS = ["#165A96", "#33816A", "#D77720", "#8656A5", "#74808B", "#A57A34", "#4E5965"]


def show_plot(figure):
    """Embed a responsive figure as HTML using the locally bundled Plotly runtime."""
    return HTML(figure.to_html(full_html=False, include_plotlyjs=False,
        config={"responsive": True, "displaylogo": False}))


def load_data():
    """Load verified study data and reconcile the dashboard's source tables."""
    monthly = pd.read_csv(ROOT / "data/clean/model_monthly.csv", parse_dates=["date"])
    forecasts = pd.read_csv(TABLES / "figure_6_monthly_intervals.csv", parse_dates=["date"])
    validation = pd.read_csv(TABLES / "controlled_benchmarks_validation_scores.csv")
    gaps = pd.read_csv(TABLES / "controlled_benchmarks_annual_gaps.csv")
    tests = pd.read_csv(TABLES / "cumulative_gap_primary_checks.csv")
    qlr = pd.read_csv(TABLES / "monthly_qlr/monthly_qlr_summary.csv")
    sites = pd.read_csv(ROOT / "data/clean/data_center_sites.csv", parse_dates=["certification_date"])
    expected = pd.date_range(monthly.date.min(), monthly.date.max(), freq="MS")
    if not monthly.date.reset_index(drop=True).equals(pd.Series(expected)):
        raise ValueError("Dashboard series must have unique consecutive monthly dates.")
    if set(forecasts.model) != set(MODELS) or not forecasts.groupby("model").size().eq(48).all():
        raise ValueError("Expected seven complete 48-month prediction paths.")
    if not set(validation.model) == set(MODELS) or validation.model.duplicated().any():
        raise ValueError("Expected one validation score for each of the seven models.")
    if not np.isfinite(forecasts[["actual", "forecast", "lower_95", "upper_95"]]).all().all():
        raise ValueError("All models need finite predictions and bounds.")
    counts = forecasts.assign(above=forecasts.actual > forecasts.upper_95).groupby("model").above.sum()
    saved = pd.read_csv(TABLES / "figure_6_interval_counts.csv").set_index("model").above_upper_95
    if not counts.reindex(MODELS).equals(saved.reindex(MODELS)):
        # CSV integer dtypes may differ across pandas versions; compare their values.
        np.testing.assert_array_equal(counts.reindex(MODELS), saved.reindex(MODELS))
    recalculated = forecasts.assign(year=forecasts.date.dt.year).groupby(["model", "year"]).actual_minus_forecast.sum()
    np.testing.assert_allclose(recalculated.sort_index(), gaps.set_index(["model", "year"]).gap.sort_index(), atol=1e-7)
    return monthly, forecasts, validation, gaps, tests, qlr, sites


def style_figure(fig, ytitle, *, top=20, bottom=45):
    """Use consistent accessible styling and axis units across dashboard figures."""
    fig.update_layout(template="plotly_white", autosize=True, margin=dict(l=58, r=20, t=top, b=bottom),
        font=dict(family="Segoe UI, Arial, sans-serif", size=12, color="#243849"),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="white",
        hovermode="x unified", legend=dict(orientation="h", y=1.1, x=0),
        yaxis_title=ytitle, xaxis_title=None)
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="#E8EDF2", zerolinecolor="#BEC8D1")
    return fig


def raw_series(monthly):
    """Plot the untransformed monthly self-supplied intake series in billion gallons."""
    fig = go.Figure(go.Scatter(x=monthly.date, y=monthly.self_supplied_billion_gallons,
        name="Actual intake", mode="lines", line=dict(color="#165A96", width=2),
        hovertemplate="%{y:.2f} billion gallons<extra></extra>"))
    fig.add_vrect(x0="2022-01-01", x1=monthly.date.max(), fillcolor="#FF8200", opacity=.07, line_width=0)
    fig.add_vline(x="2022-01-01", line_width=1, line_dash="dot", line_color="#AA6025")
    fig.add_annotation(x="2022-01-01", y=1.02, yref="paper", text="Comparison begins", showarrow=False, xanchor="left", font=dict(size=11))
    fig.update_layout(showlegend=False)
    fig.update_xaxes(rangeslider_visible=True, rangeslider_thickness=.08)
    return style_figure(fig, "Billion gallons / month", top=28)


def certification_chart(sites, monthly):
    """Count first-listed site certifications by year within the study period."""
    first, last = monthly.date.dt.year.min(), monthly.date.dt.year.max()
    counts = sites.loc[sites.certification_date.dt.year.between(first, last)].certification_date.dt.year.value_counts().reindex(range(first, last + 1), fill_value=0).sort_index()
    fig = go.Figure(go.Bar(x=counts.index, y=counts, marker_color="#D77720", name="New certifications",
        hovertemplate="%{x}: %{y} sites<extra></extra>"))
    fig.update_layout(showlegend=False)
    fig.update_xaxes(dtick=4)
    return style_figure(fig, "Newly certified sites")


def forecast_chart(forecasts):
    """Compare all seven fixed-origin forecasts with their monthly 95% intervals."""
    fig = go.Figure()
    for i, model in enumerate(MODELS):
        data = forecasts.loc[forecasts.model.eq(model)].sort_values("date")
        visible = i == 0
        color = COLORS[i]
        rgb = tuple(int(color[k:k+2], 16) for k in (1, 3, 5))
        fill = f"rgba({rgb[0]},{rgb[1]},{rgb[2]},0.17)"
        fig.add_trace(go.Scatter(x=data.date, y=data.lower_95, line=dict(width=0), hoverinfo="skip", showlegend=False, visible=visible))
        fig.add_trace(go.Scatter(x=data.date, y=data.upper_95, fill="tonexty", fillcolor=fill, line=dict(width=0),
            name="Pointwise 95% prediction interval", hoverinfo="skip", visible=visible))
        fig.add_trace(go.Scatter(x=data.date, y=data.forecast, name="Prediction", line=dict(color=color, width=2.5), visible=visible,
            hovertemplate="Prediction: %{y:.2f}<extra></extra>"))
        fig.add_trace(go.Scatter(x=data.date, y=data.actual, name="Actual intake", line=dict(color="#242D35", width=2.5), visible=visible,
            hovertemplate="Actual: %{y:.2f}<extra></extra>"))
        above = data.loc[data.actual > data.upper_95]
        fig.add_trace(go.Scatter(x=above.date, y=above.actual, mode="markers", marker=dict(color="#B3463C", size=7),
            name="Above upper bound", visible=visible, hovertemplate="Above 95% band: %{y:.2f}<extra></extra>"))
    buttons = []
    for i, model in enumerate(MODELS):
        visible = [j // 5 == i for j in range(len(MODELS) * 5)]
        data = forecasts.loc[forecasts.model.eq(model)]
        n = int((data.actual > data.upper_95).sum())
        buttons.append(dict(label=LABELS[model], method="update", args=[{"visible":visible},
            {"annotations":[dict(x=0, y=1.01, xref="paper", yref="paper", xanchor="left", yanchor="bottom", showarrow=False,
                text=f"{n} of {len(data)} months above the upper bound", font=dict(size=12, color="#56687B"))]}]))
    fig = style_figure(fig, "Billion gallons / month", top=110, bottom=35)
    first = forecasts.loc[forecasts.model.eq(MODELS[0])]
    fig.update_layout(updatemenus=[dict(buttons=buttons, direction="down", x=0, y=1.27, xanchor="left", yanchor="top", active=0)],
        legend=dict(orientation="h", y=1.14, x=0, font=dict(size=11)),
        annotations=[dict(x=0, y=1.01, xref="paper", yref="paper", xanchor="left", yanchor="bottom", showarrow=False,
            text=f"{int((first.actual > first.upper_95).sum())} of {len(first)} months above the upper bound", font=dict(size=12, color="#56687B"))])
    return fig


def annual_chart(gaps):
    """Plot annual actual-minus-predicted gaps without treating point gaps as tests."""
    fig = go.Figure()
    for i, model in enumerate(MODELS):
        data = gaps.loc[gaps.model.eq(model)].sort_values("year")
        fig.add_trace(go.Scatter(x=data.year, y=data.gap, name=LABELS[model], mode="lines+markers",
            line=dict(color=COLORS[i], width=2), hovertemplate="%{y:.1f} billion gallons<extra>%{fullData.name}</extra>"))
    fig = style_figure(fig, "Annual gap, billion gallons", top=15, bottom=65)
    fig.update_layout(legend=dict(orientation="h", y=-.25, x=0, font=dict(size=10)))
    fig.add_hline(y=0, line_width=1, line_color="#798896")
    fig.update_xaxes(dtick=1)
    return fig


def html_table(data, note=""):
    """Render an escaped, scrollable HTML results table and its explanatory note."""
    return HTML(data.to_html(index=False, border=0, classes="results-table", escape=False) +
        f'<p class="table-note">{note}</p>')


def validation_table(validation):
    """Report fixed-origin validation accuracy and each model's recorded AIC/BIC."""
    data = validation.sort_values("RMSE").copy()
    result = pd.DataFrame({"Model":data.model.map(LABELS), "Controls":np.where(data.information_set.str.startswith("conditional"), "Yes", "No"),
        "MAE":data.MAE.map(lambda v:f"{v:.3f}"), "RMSE":data.RMSE.map(lambda v:f"{v:.3f}"),
        "Mean error":data.mean_actual_minus_forecast.map(lambda v:f"{v:+.3f}"),
        "AIC":data.AIC_record_only.map(lambda v:f"{v:.2f}" if pd.notna(v) else "—"),
        "BIC":data.BIC_record_only.map(lambda v:f"{v:.2f}" if pd.notna(v) else "—")})
    return html_table(result, "Fit: 2010–2019. Fixed-origin validation: 2020–2021. Errors are billion gallons per month; mean error = actual − predicted. Lower MAE/RMSE is better. AIC/BIC describe each model's own fit and should not be ranked across different integration/initialization schemes.")


def uncertainty_table(forecasts, tests):
    """Display monthly exceedance counts beside the separate cumulative-gap tests."""
    tests = tests.set_index("model").reindex(MODELS)
    counts = forecasts.assign(above=forecasts.actual > forecasts.upper_95).groupby("model").above.sum().reindex(MODELS)
    values = []
    for model, row in tests.iterrows():
        p = row.conditional_two_sided_p
        label = "&lt; .001" if p < .001 else f"{p:.4f}".rstrip("0")
        if p < .05:
            label = f"<strong>{label}</strong>"
        if "Residual dependence" in str(row.diagnostic_note):
            label += " †"
        values.append(label)
    return html_table(pd.DataFrame({"Model":[LABELS[m] for m in MODELS], "Months above 95% upper bound":counts.to_numpy(),
        "Total gap (bn gal)":tests.gap.map(lambda v:f"{v:.1f}").to_numpy(), "Two-sided p-value":values}),
        "Bold p-values are below .05. Counts refer to pointwise monthly prediction intervals, not separate significance tests. Cumulative-gap p-values are Gaussian model-conditional checks using cross-month forecast covariance. Parameters and supplied controls are fixed; parameter-estimation and model-selection uncertainty are excluded. † Residual-dependence flags remain for ETSX and regression + seasonal-naive errors.")


def annual_table(gaps):
    """Present annual point gaps for all models in the same units as the paper."""
    data = gaps.pivot(index="model", columns="year", values="gap").reindex(MODELS)
    data.index = data.index.map(LABELS)
    data = data.map(lambda v:f"{v:.1f}").reset_index(names="Model")
    return html_table(data, "Billion gallons per year. Positive values mean actual intake exceeded the annual point prediction. Positive gaps do not by themselves establish statistical significance.")


def qlr_table(qlr):
    """Summarize the corrected monthly-grid bootstrap QLR searches."""
    labels = {"original_training":"Unadjusted intake, 2010–2021", "original_full":"Unadjusted intake, 2010–2025", "consistent_training":"Consistent-reporting sensitivity, 2010–2021"}
    data = qlr.copy()
    result = pd.DataFrame({"Series / sample":data.case.map(labels), "Strongest candidate":pd.to_datetime(data.strongest_candidate).dt.strftime("%b %Y"),
        "Dates searched":data.candidate_count, "QLR":data.QLR.map(lambda v:f"{v:.3f}"), "Bootstrap p":data.bootstrap_p.map(lambda v:f"{v:.3f}"),
        "Replications":data.bootstrap_repetitions})
    return html_table(result, "Every eligible monthly break date is searched, leaving at least 36 observations on each side. The p-value is for the overall search, not an unadjusted test at the maximizer. Unadjusted intake uses the original SARIMA error specification; this is separate from the controlled forecast comparisons.")
