"""Streamlit dashboard: live PM2.5 forecast for Bangladeshi cities.

Run with:
    streamlit run app.py
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import CITIES, DATA_DIR, MODEL_DIR, PM25_CATEGORIES, pm25_category
from src.forecast import live_forecast, load_bundle

st.set_page_config(page_title="Bangladesh Air Forecast", page_icon="🌫️", layout="wide")

MODEL_COLOUR = "#1f6feb"
BASELINE_COLOURS = {"persistence": "#8b949e", "same_hour_last_day": "#c9a227"}
NAMES = {"model": "Model", "persistence": "Baseline: same as now",
         "same_hour_last_day": "Baseline: same hour yesterday"}


@st.cache_resource
def get_bundle() -> dict:
    return load_bundle()


@st.cache_data(ttl=1800, show_spinner="Getting the latest data...")
def get_forecast(city: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    return live_forecast(city, get_bundle())


@st.cache_data
def get_metrics() -> dict:
    return json.loads((MODEL_DIR / "metrics.json").read_text())


@st.cache_data
def get_test() -> pd.DataFrame:
    test = pd.read_parquet(DATA_DIR / "test_predictions.parquet")
    test["error"] = test["pred"] - test["y"]
    return test


@st.cache_data
def get_history() -> pd.DataFrame:
    return pd.read_parquet(DATA_DIR / "history.parquet")


def add_category_bands(fig: go.Figure, top: float) -> None:
    """Shade the chart background by health category."""
    low = 0.0
    for limit, label, colour in PM25_CATEGORIES:
        if low >= top:
            break
        fig.add_hrect(y0=low, y1=min(limit, top), fillcolor=colour, opacity=0.08, line_width=0)
        low = limit


def forecast_tab(city: str) -> None:
    try:
        history, forecast = get_forecast(city)
    except Exception as error:  # network problems should not crash the page
        st.error(f"Could not get live data right now. Please try again later. ({error})")
        return

    now_value = float(history["pm2_5"].iloc[-1])
    now_time = history["time"].iloc[-1]
    label, colour = pm25_category(now_value)
    next_day = forecast[forecast["horizon"] <= 24]
    peak = next_day.loc[next_day["pred"].idxmax()]
    best = next_day.loc[next_day["pred"].idxmin()]

    a, b, c, d = st.columns(4)
    a.metric("PM2.5 now", f"{now_value:.0f} µg/m³")
    a.markdown(f"<span style='color:{colour};font-weight:600'>{label}</span>",
               unsafe_allow_html=True)
    b.metric("Average, next 24 hours", f"{next_day['pred'].mean():.0f} µg/m³")
    c.metric("Worst hour, next 24 hours", f"{peak['pred']:.0f} µg/m³",
             f"{peak['target_time']:%a %I %p}", delta_color="off")
    d.metric("Cleanest hour, next 24 hours", f"{best['pred']:.0f} µg/m³",
             f"{best['target_time']:%a %I %p}", delta_color="off")

    recent = history[history["time"] >= now_time - pd.Timedelta(days=4)]
    top = max(recent["pm2_5"].max(), forecast["pred_high"].max()) * 1.08
    fig = go.Figure()
    add_category_bands(fig, top)
    fig.add_trace(go.Scatter(
        x=pd.concat([forecast["target_time"], forecast["target_time"][::-1]]),
        y=pd.concat([forecast["pred_high"], forecast["pred_low"][::-1]]),
        fill="toself", fillcolor="rgba(31,111,235,0.18)", line=dict(width=0),
        hoverinfo="skip", name="Likely range"))
    fig.add_trace(go.Scatter(x=recent["time"], y=recent["pm2_5"], name="Measured",
                             line=dict(color="#24292f", width=2)))
    joined_x = pd.concat([pd.Series([now_time]), forecast["target_time"]])
    joined_y = pd.concat([pd.Series([now_value]), forecast["pred"]])
    fig.add_trace(go.Scatter(x=joined_x, y=joined_y, name="Forecast",
                             line=dict(color=MODEL_COLOUR, width=3)))
    fig.add_vline(x=now_time, line_dash="dot", line_color="#57606a")
    fig.update_layout(height=430, margin=dict(l=10, r=10, t=30, b=10),
                      yaxis_title="PM2.5 (µg/m³)", yaxis_range=[0, top],
                      hovermode="x unified", legend=dict(orientation="h", y=1.1))
    st.plotly_chart(fig, width="stretch")

    daily = forecast.assign(day=forecast["target_time"].dt.strftime("%a %d %b"))
    table = daily.groupby("day", sort=False).agg(
        average=("pred", "mean"), highest=("pred", "max"),
        rain_mm=("rain", "sum"), wind_kmh=("wind_speed", "mean")).round(0)
    table["category"] = [pm25_category(v)[0] for v in table["average"]]
    table.columns = ["Average PM2.5", "Highest PM2.5", "Rain (mm)", "Wind (km/h)", "Category"]
    st.dataframe(table, width="stretch")
    st.caption(f"Last reading: {now_time:%d %b %Y, %I %p} (Dhaka time). "
               "The shaded band is the range the model expects most of the time.")


def accuracy_tab() -> None:
    metrics = get_metrics()
    overall = metrics["overall"]
    gain = 1 - overall["model"]["mae"] / overall["persistence"]["mae"]
    st.write(f"Tested on **{metrics['test_start']} to {metrics['test_end']}**, "
             f"a period the model never saw in training "
             f"({metrics['test_rows']:,} forecasts).")
    a, b, c = st.columns(3)
    a.metric("Model average error", f"{overall['model']['mae']:.1f} µg/m³")
    b.metric("Best simple baseline", f"{min(overall['persistence']['mae'], overall['same_hour_last_day']['mae']):.1f} µg/m³")
    c.metric("Better than 'same as now'", f"{gain:.0%}")

    test = get_test()
    by_hour = test.groupby("horizon").apply(lambda g: pd.Series({
        "model": (g["pred"] - g["y"]).abs().mean(),
        "persistence": (g["baseline_persistence"] - g["y"]).abs().mean(),
        "same_hour_last_day": (g["baseline_same_hour"] - g["y"]).abs().mean(),
    }), include_groups=False)
    fig = go.Figure()
    for key in ["persistence", "same_hour_last_day"]:
        fig.add_trace(go.Scatter(x=by_hour.index, y=by_hour[key], name=NAMES[key],
                                 line=dict(color=BASELINE_COLOURS[key], width=2, dash="dash")))
    fig.add_trace(go.Scatter(x=by_hour.index, y=by_hour["model"], name=NAMES["model"],
                             line=dict(color=MODEL_COLOUR, width=3)))
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=40, b=10),
                      title="Average error by hours ahead (lower is better)",
                      xaxis_title="Hours ahead", yaxis_title="Average error (µg/m³)",
                      legend=dict(orientation="h", y=-0.25))
    st.plotly_chart(fig, width="stretch")

    left, right = st.columns(2)
    city_table = pd.DataFrame({NAMES[k]: {city: v[k]["mae"] for city, v in metrics["by_city"].items()}
                               for k in NAMES}).round(1)
    left.subheader("Average error by city")
    left.dataframe(city_table, width="stretch")
    importance = pd.Series(metrics["feature_importance"]).head(10)[::-1]
    fig = go.Figure(go.Bar(x=importance.values * 100, y=importance.index, orientation="h",
                           marker_color=MODEL_COLOUR))
    fig.update_layout(height=330, margin=dict(l=10, r=10, t=10, b=10),
                      xaxis_title="Share of importance in the 13-72 hour model (%)")
    right.subheader("What the model relies on")
    right.plotly_chart(fig, width="stretch")


def failures_tab() -> None:
    metrics = get_metrics()
    test = get_test()
    st.write("Every model has weak spots. These are the main ones for this model, "
             "measured on the same unseen test period.")

    bins = [0, 35.4, 55.4, 125.4, 225.4, np.inf]
    labels = ["0-35", "35-55", "55-125", "125-225", "225+"]
    level = pd.cut(test["y"], bins=bins, labels=labels, include_lowest=True)
    by_level = test.groupby(level, observed=True).agg(
        forecasts=("y", "size"), average_error=("error", lambda e: e.abs().mean()),
        bias=("error", "mean"))
    left, right = st.columns(2)
    fig = go.Figure(go.Bar(x=by_level.index.astype(str), y=by_level["bias"],
                           marker_color=["#d13b3b" if v < 0 else MODEL_COLOUR
                                         for v in by_level["bias"]]))
    fig.update_layout(height=340, margin=dict(l=10, r=10, t=40, b=10),
                      title="Too high or too low? (by real pollution level)",
                      xaxis_title="Real PM2.5 (µg/m³)",
                      yaxis_title="Forecast minus real (µg/m³)")
    left.plotly_chart(fig, width="stretch")
    worst_level = by_level["bias"].idxmin()
    left.caption(f"Red bars mean the forecast was too low. On the dirtiest hours "
                 f"({worst_level} µg/m³) it is too low by "
                 f"{abs(by_level['bias'].min()):.0f} on average: the model misses "
                 "the size of big pollution spikes.")

    month = test["target_time"].dt.to_period("M").astype(str)
    by_month = test.groupby(month).agg(model=("error", lambda e: e.abs().mean()),
                                       real=("y", "mean"))
    fig = go.Figure()
    fig.add_trace(go.Bar(x=by_month.index, y=by_month["model"], name="Average error",
                         marker_color=MODEL_COLOUR))
    fig.add_trace(go.Scatter(x=by_month.index, y=by_month["real"], name="Real PM2.5 level",
                             yaxis="y2", line=dict(color="#24292f", width=2)))
    fig.update_layout(height=340, margin=dict(l=10, r=10, t=40, b=10),
                      title="Error grows as winter pollution arrives",
                      yaxis_title="Average error (µg/m³)",
                      yaxis2=dict(overlaying="y", side="right", title="Real PM2.5",
                                  showgrid=False, rangemode="tozero"),
                      legend=dict(orientation="h", y=-0.2))
    right.plotly_chart(fig, width="stretch")
    right.caption("The test period runs from monsoon into winter. Error is small "
                  "in clean months and several times larger in polluted ones.")

    st.subheader("Other limits")
    st.markdown(
        f"- **The range is too narrow.** It is meant to contain the real value 80% of "
        f"the time, but in testing it did so **{metrics['coverage_80']:.0%}** of the time.\n"
        "- **Weather in testing was the real weather.** The live forecast must use a "
        "weather forecast, which has its own errors, so live accuracy will be a bit worse.\n"
        "- **The data is modelled, not measured.** PM2.5 here comes from the CAMS "
        "atmosphere model (through Open-Meteo), not from ground sensors. Local events "
        "like a fire or traffic jam near you are not in it.\n"
        "- **Short history.** Data starts in August 2022, so the model has seen "
        "only four winters.")

    st.subheader("The 10 worst forecasts (24 hours ahead)")
    day = test[test["horizon"] == 24].copy()
    day["miss"] = day["error"].abs()
    worst = day.nlargest(10, "miss")[["city", "target_time", "y", "pred", "error",
                                      "target_wind_speed", "target_rain"]]
    worst = worst.round({"y": 1, "pred": 1, "error": 1, "target_wind_speed": 1,
                         "target_rain": 1})
    worst.columns = ["City", "Time", "Real", "Forecast", "Forecast minus real",
                     "Wind (km/h)", "Rain (mm)"]
    st.dataframe(worst, width="stretch", hide_index=True)


def explore_tab() -> None:
    history = get_history()
    colours = dict(zip(CITIES, ["#1f6feb", "#2e9e4f", "#e8871e", "#8e44ad"]))
    left, right = st.columns(2)

    monthly = (history.assign(month=history["time"].dt.month)
               .groupby(["city", "month"])["pm2_5"].mean().unstack(0))
    names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    fig = go.Figure()
    for city in CITIES:
        fig.add_trace(go.Scatter(x=names, y=monthly[city], name=city,
                                 line=dict(color=colours[city], width=2.5)))
    fig.update_layout(height=360, margin=dict(l=10, r=10, t=40, b=10),
                      title="Winter is the dirty season", yaxis_title="Average PM2.5 (µg/m³)",
                      legend=dict(orientation="h", y=-0.2))
    left.plotly_chart(fig, width="stretch")

    hourly = (history.assign(hour=history["time"].dt.hour)
              .groupby(["city", "hour"])["pm2_5"].mean().unstack(0))
    fig = go.Figure()
    for city in CITIES:
        fig.add_trace(go.Scatter(x=hourly.index, y=hourly[city], name=city,
                                 line=dict(color=colours[city], width=2.5)))
    fig.update_layout(height=360, margin=dict(l=10, r=10, t=40, b=10),
                      title="Afternoons are cleanest, nights are worst",
                      xaxis_title="Hour of day", yaxis_title="Average PM2.5 (µg/m³)",
                      legend=dict(orientation="h", y=-0.3))
    right.plotly_chart(fig, width="stretch")

    dhaka = history[history["city"] == "Dhaka"]
    wind_bins = pd.cut(dhaka["wind_speed_10m"], [0, 3, 6, 9, 12, 15, 20, 60])
    wind = dhaka.groupby(wind_bins, observed=True)["pm2_5"].mean()
    wet = dhaka.groupby(dhaka["precipitation"] > 0.1)["pm2_5"].mean()
    fig = go.Figure(go.Bar(x=[f"{int(i.left)}-{int(i.right)}" for i in wind.index],
                           y=wind.values, marker_color=MODEL_COLOUR))
    fig.update_layout(height=340, margin=dict(l=10, r=10, t=40, b=10),
                      title="Dhaka: more wind, cleaner air",
                      xaxis_title="Wind speed (km/h)", yaxis_title="Average PM2.5 (µg/m³)")
    left.plotly_chart(fig, width="stretch")
    right.subheader("Dhaka in numbers")
    a, b = right.columns(2)
    a.metric("Average PM2.5", f"{dhaka['pm2_5'].mean():.0f} µg/m³")
    b.metric("WHO yearly guideline", "5 µg/m³")
    a.metric("Dry hours", f"{wet.get(False, float('nan')):.0f} µg/m³")
    b.metric("Rainy hours", f"{wet.get(True, float('nan')):.0f} µg/m³")
    unhealthy = (dhaka["pm2_5"] > 55.4).mean()
    right.write(f"Dhaka's air was in the **Unhealthy** range or worse for "
                f"**{unhealthy:.0%}** of all hours since {dhaka['time'].min():%B %Y}.")


def main() -> None:
    st.title("Bangladesh Air Quality Forecast")
    st.caption("72-hour PM2.5 forecast from a LightGBM model, using Open-Meteo "
               "air quality and weather data.")
    city = st.sidebar.selectbox("City", list(CITIES))
    st.sidebar.markdown("**PM2.5 health categories (µg/m³)**")
    low = 0.0
    for limit, label, colour in PM25_CATEGORIES:
        span = f"{low:.0f}+" if np.isinf(limit) else f"{low:.0f}-{limit:.0f}"
        st.sidebar.markdown(f"<span style='color:{colour}'>■</span> {label} ({span})",
                            unsafe_allow_html=True)
        low = limit
    st.sidebar.caption(f"Model trained on data up to {get_bundle()['trained_until']}.")

    tabs = st.tabs(["Forecast", "How accurate is it?", "Where it fails", "Explore the data"])
    with tabs[0]:
        st.subheader(city)
        forecast_tab(city)
    with tabs[1]:
        accuracy_tab()
    with tabs[2]:
        failures_tab()
    with tabs[3]:
        explore_tab()


main()
