
from pathlib import Path
import json
import html

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from preprocess import ROOT, OUT

# ============================================================
# MARKETPULSE - SIMPLE STOCK INTELLIGENCE DASHBOARD
# ============================================================

st.set_page_config(
    page_title="MarketPulse | Stock Intelligence",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

ROOT = Path(ROOT)
OUT = Path(OUT)
OUTPUTS = ROOT / "outputs"

BG = "#0B1220"
CARD = "#152238"
BLUE = "#408BFF"
GREEN = "#30D5A0"
RED = "#FF738B"
GOLD = "#F7C66B"
WHITE = "#FFFFFF"
MUTED = "#D4E2F5"

# ============================================================
# 1. DASHBOARD DESIGN
# No triple quotation marks are used.
# ============================================================

css = (
    "<style>"

    ".stApp, "
    "[data-testid='stAppViewContainer'], "
    "[data-testid='stHeader'] {"
    "background-color: #0B1220 !important;"
    "color: #FFFFFF !important;"
    "}"

    "[data-testid='stSidebar'] {"
    "background-color: #101B2E !important;"
    "border-right: 1px solid #283B56;"
    "}"

    ".block-container {"
    "max-width: 1450px;"
    "padding-top: 1.5rem;"
    "padding-bottom: 2rem;"
    "}"

    ".stApp h1, .stApp h2, .stApp h3, "
    ".stApp h4, .stApp p, .stApp label {"
    "color: #FFFFFF !important;"
    "}"

    "[data-testid='stCaptionContainer'] p {"
    "color: #D4E2F5 !important;"
    "}"

    "[data-testid='stSidebar'] label {"
    "color: #FFFFFF !important;"
    "}"

    "[data-testid='stMetric'] {"
    "background-color: #152238;"
    "border: 1px solid #41618A;"
    "border-radius: 14px;"
    "padding: 18px;"
    "}"

    "[data-testid='stMetricLabel'] *, "
    "[data-testid='stMetricValue'] * {"
    "color: #FFFFFF !important;"
    "}"

    "[data-testid='stPlotlyChart'] {"
    "background-color: #152238 !important;"
    "border: 1px solid #41618A;"
    "border-radius: 14px;"
    "padding: 8px;"
    "}"

    ".stButton button, .stDownloadButton button {"
    "background-color: #2878F0 !important;"
    "color: #FFFFFF !important;"
    "border-radius: 9px;"
    "border: 1px solid #408BFF;"
    "}"

    ".hero {"
    "background: linear-gradient(115deg,#142640,#101C30);"
    "border: 1px solid #41618A;"
    "border-radius: 16px;"
    "padding: 24px;"
    "margin-bottom: 20px;"
    "}"

    ".hero-title {"
    "color: #FFFFFF !important;"
    "font-size: 30px;"
    "font-weight: 800;"
    "}"

    ".hero-subtitle {"
    "color: #D4E2F5 !important;"
    "font-size: 14px;"
    "margin-top: 8px;"
    "}"

    ".simple-card {"
    "background-color: #152238;"
    "border: 1px solid #41618A;"
    "border-radius: 14px;"
    "padding: 20px;"
    "margin: 10px 0;"
    "min-height: 140px;"
    "}"

    ".card-label {"
    "color: #8FD3FF !important;"
    "font-size: 14px;"
    "font-weight: 700;"
    "}"

    ".card-value {"
    "color: #FFFFFF !important;"
    "font-size: 25px;"
    "font-weight: 800;"
    "margin-top: 8px;"
    "overflow-wrap: anywhere;"
    "}"

    ".card-desc {"
    "color: #D4E2F5 !important;"
    "font-size: 14px;"
    "line-height: 1.6;"
    "margin-top: 8px;"
    "}"

    ".notice {"
    "background-color: #192A44;"
    "border: 1px solid #41618A;"
    "border-radius: 10px;"
    "padding: 16px;"
    "color: #FFFFFF !important;"
    "margin: 12px 0;"
    "line-height: 1.6;"
    "}"

    "hr {"
    "border-color: #41618A !important;"
    "}"

    "</style>"
)

st.markdown(css, unsafe_allow_html=True)


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def numeric(value):
    try:
        value = float(value)

        if np.isfinite(value):
            return value

        return np.nan

    except (TypeError, ValueError, OverflowError):
        return np.nan


def money(value):
    value = numeric(value)

    if np.isfinite(value):
        return f"₹{value:,.2f}"

    return "N/A"


def safe(value):
    return html.escape(str(value))


def card(label, value, description=""):

    content = (
        '<div class="simple-card">'
        '<div class="card-label">'
        + safe(label)
        + '</div>'
        '<div class="card-value">'
        + safe(value)
        + '</div>'
        '<div class="card-desc">'
        + safe(description)
        + '</div>'
        '</div>'
    )

    st.markdown(
        content,
        unsafe_allow_html=True
    )


def notice(message):

    content = (
        '<div class="notice">'
        + safe(message)
        + '</div>'
    )

    st.markdown(
        content,
        unsafe_allow_html=True
    )


# ============================================================
# 3. GRAPH DESIGN - VISIBLE WHITE TEXT
# ============================================================

def styled_chart(fig, height=380):

    fig.update_layout(
        template="plotly_dark",

        height=height,

        paper_bgcolor=CARD,
        plot_bgcolor=CARD,

        font=dict(
            family="Arial",
            color=WHITE,
            size=14
        ),

        title=dict(
            font=dict(
                color=WHITE,
                size=19
            ),
            x=0.03
        ),

        margin=dict(
            l=65,
            r=30,
            t=80,
            b=60
        ),

        hovermode="x unified",

        hoverlabel=dict(
            bgcolor="#263951",
            bordercolor=BLUE,
            font=dict(
                color=WHITE,
                size=13
            )
        ),

        legend=dict(
            orientation="h",
            x=0,
            y=1.12,
            font=dict(
                color=WHITE,
                size=13
            ),
            bgcolor="rgba(0,0,0,0)"
        ),

        xaxis=dict(
            showgrid=True,
            gridcolor="#34465F",
            tickfont=dict(
                color=WHITE,
                size=12
            ),
            title_font=dict(
                color=WHITE,
                size=14
            ),
            linecolor=MUTED,
            automargin=True
        ),

        yaxis=dict(
            showgrid=True,
            gridcolor="#34465F",
            tickfont=dict(
                color=WHITE,
                size=12
            ),
            title_font=dict(
                color=WHITE,
                size=14
            ),
            linecolor=MUTED,
            automargin=True
        )
    )

    fig.update_traces(
        selector=dict(type="bar"),
        textfont=dict(
            color=WHITE,
            size=14
        ),
        cliponaxis=False
    )

    return fig


def display_chart(fig, height=380):

    st.plotly_chart(
        styled_chart(fig, height),
        use_container_width=True,
        theme=None,
        config={
            "displaylogo": False,
            "responsive": True
        }
    )


def simple_line(
    dates,
    values,
    title,
    y_label,
    color=BLUE,
    height=380
):

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=dates,
            y=values,
            mode="lines",
            name=y_label,
            line=dict(
                color=color,
                width=3
            ),
            hovertemplate=(
                "%{x|%d %b %Y}<br>"
                "%{y:,.2f}"
                "<extra></extra>"
            )
        )
    )

    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title=y_label,
        showlegend=False
    )

    display_chart(fig, height)


# ============================================================
# 4. LOAD EXISTING DATA
# ============================================================

@st.cache_data
def load_data(path):

    data = pd.read_csv(path)

    if not {"Date", "Price"}.issubset(data.columns):
        raise ValueError(
            "Date or Price column is missing."
        )

    data["Date"] = pd.to_datetime(
        data["Date"],
        errors="coerce"
    )

    data["Price"] = pd.to_numeric(
        data["Price"],
        errors="coerce"
    )

    return (
        data.dropna(subset=["Date", "Price"])
        .sort_values("Date")
        .reset_index(drop=True)
    )


if not OUT.exists():

    st.error(
        "Processed dataset not found. "
        "Run python preprocess.py first."
    )

    st.stop()


try:

    df = load_data(str(OUT))

except (
    OSError,
    ValueError,
    pd.errors.ParserError
) as error:

    st.error(f"Unable to load data: {error}")
    st.stop()


if df.empty:

    st.error("The dataset is empty.")
    st.stop()


# ============================================================
# 5. SIDEBAR NAVIGATION
# ============================================================

PAGES = [
    "📈 Dashboard",
    "📊 Market Analytics",
    "🤖 AI Predictions",
    "📁 Historical Data"
]

PERIODS = {
    "1M": 21,
    "3M": 63,
    "6M": 126,
    "1Y": 252,
    "2Y": 504,
    "ALL": len(df)
}

with st.sidebar:

    st.title("📈 MarketPulse")

    st.caption(
        "STOCK INTELLIGENCE PLATFORM"
    )

    st.divider()

    st.markdown("### Navigation")

    page = st.radio(
        "Select Page",
        PAGES,
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown("### Selected Stock")

    st.markdown("**ADANIPORTS (NSE)**")

    st.divider()

    st.markdown("### Dataset Status")

    st.caption("Dataset loaded successfully")

    st.caption(
        f"Total records: {len(df):,}"
    )

    st.caption(
        f"Latest date: {df['Date'].max():%d %b %Y}"
    )

    st.divider()


    st.caption(
        "Historical data, not live market data."
    )


# ============================================================
# 6. MAIN HEADER
# ============================================================

st.markdown(
    '<div class="hero">'
    '<div class="hero-title">'
    '📈 MarketPulse Stock Dashboard'
    '</div>'
    '<div class="hero-subtitle">'
    'Understand stock prices, market trends and '
    'AI predictions in simple language.'
    '</div>'
    '</div>',
    unsafe_allow_html=True
)


# ============================================================
# 7. SELECT TIME PERIOD
# ============================================================

st.markdown("### Select Time Period")

period = st.radio(
    "Time Period",
    list(PERIODS.keys()),
    index=3,
    horizontal=True,
    label_visibility="collapsed"
)

view = df.tail(PERIODS[period]).copy()

latest_price = numeric(
    view.iloc[-1]["Price"]
)

start_price = numeric(
    view.iloc[0]["Price"]
)

price_change = latest_price - start_price

change_percent = (
    price_change / start_price * 100
    if np.isfinite(start_price) and start_price != 0
    else np.nan
)

change_text = (
    f"{change_percent:+.2f}%"
    if np.isfinite(change_percent)
    else "N/A"
)

highest_price = view["Price"].max()

lowest_price = view["Price"].min()


if not np.isfinite(change_percent):

    direction = "Unknown"

    explanation = (
        "Insufficient information to determine "
        "the price movement."
    )

elif change_percent > 0:

    direction = "📈 Increased"

    explanation = (
        "The stock price increased during "
        "the selected period."
    )

elif change_percent < 0:

    direction = "📉 Decreased"

    explanation = (
        "The stock price decreased during "
        "the selected period."
    )

else:

    direction = "➡️ Unchanged"

    explanation = (
        "The starting and ending prices are equal."
    )


# ============================================================
# 8. PAGE 1 - SIMPLE DASHBOARD
# ============================================================

def show_dashboard():

    st.subheader("Stock Overview")

    st.caption(
        f"Historical analysis from "
        f"{view['Date'].min():%d %b %Y} to "
        f"{view['Date'].max():%d %b %Y}"
    )

    c1, c2, c3 = st.columns(3)

    with c1:

        card(
            "Latest Historical Price",
            money(latest_price),
            "Last recorded price in the dataset."
        )

    with c2:

        card(
            "Overall Price Change",
            change_text,
            "Price change during the selected period."
        )

    with c3:

        card(
            "Stock Direction",
            direction,
            explanation
        )

    st.subheader("Stock Price Movement")

    st.caption(
        "The blue line shows how the stock price "
        "changed over time."
    )

    simple_line(
        view["Date"],
        view["Price"],
        "ADANIPORTS Price History",
        "Price (₹)",
        BLUE,
        420
    )

    st.subheader("Price Summary")

    a, b = st.columns(2)

    with a:

        card(
            "Highest Price",
            money(highest_price),
            "Highest recorded price in this period."
        )

    with b:

        card(
            "Lowest Price",
            money(lowest_price),
            "Lowest recorded price in this period."
        )

    st.subheader("Simple Market Explanation")

    card(
        "What happened to the stock?",
        direction,
        (
            f"The price moved from {money(start_price)} "
            f"to {money(latest_price)}. "
            f"The overall change was {change_text}."
        )
    )

    notice(
        "How to read the graph: "
        "An upward line means the price increased. "
        "A downward line means the price decreased."
    )

    st.caption(
        "Past performance does not guarantee "
        "future stock performance."
    )


# ============================================================
# 9. PAGE 2 - SIMPLE MARKET ANALYTICS
# ============================================================

def show_analytics():

    st.subheader("Market Analytics")

    st.caption(
        "Understand price movement and market risk "
        "without complicated technical indicators."
    )

    # PRICE CHANGE GRAPH

    st.markdown("### 1. Price Growth or Decline")

    if np.isfinite(start_price) and start_price != 0:

        growth = (
            view["Price"] / start_price - 1
        ) * 100

    else:

        growth = pd.Series(
            np.nan,
            index=view.index
        )

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=view["Date"],
            y=growth,
            mode="lines",
            name="Price Change",
            line=dict(
                color=BLUE,
                width=3
            )
        )
    )

    fig.add_hline(
        y=0,
        line_dash="dash",
        line_color=GOLD
    )

    fig.update_layout(
        title="Stock Price Change",
        xaxis_title="Date",
        yaxis_title="Change (%)",
        showlegend=False
    )

    display_chart(fig, 380)

    card(
        "Overall Price Change",
        change_text,
        "Above zero means the stock gained value. "
        "Below zero means the stock lost value "
        "compared with the start of the period."
    )

    # VOLATILITY GRAPH

    st.markdown("### 2. Market Risk and Price Fluctuation")

    if "Rolling_Vol_20" in view.columns:

        volatility = (
            pd.to_numeric(
                view["Rolling_Vol_20"],
                errors="coerce"
            ) * 100
        )

        simple_line(
            view["Date"],
            volatility,
            "Historical Price Volatility",
            "Annualized Volatility (%)",
            GOLD,
            380
        )

        latest_vol = numeric(
            volatility.iloc[-1]
        )

        vol_text = (
            f"{latest_vol:.2f}%"
            if np.isfinite(latest_vol)
            else "N/A"
        )

        a, b = st.columns(2)

        with a:

            card(
                "Latest Historical Volatility",
                vol_text,
                "Measures the size of recent "
                "historical price fluctuations."
            )

        with b:

            card(
                "What is volatility?",
                "Price Fluctuation",
                "Higher volatility means larger "
                "price movements. Lower volatility "
                "means smaller price movements."
            )

    else:

        notice(
            "Volatility data is not available."
        )

    # SIMPLE TREND INFORMATION

    st.markdown("### 3. Market Summary")

    latest = view.iloc[-1]

    trend = str(
        latest.get("Trend", "Unavailable")
    )

    risk = str(
        latest.get("Risk_Regime", "Unavailable")
    )

    a, b = st.columns(2)

    with a:

        card(
            "Historical Market Trend",
            trend,
            "Trend classification from the "
            "processed dataset."
        )

    with b:

        card(
            "Historical Risk Level",
            risk,
            "Risk classification based on "
            "historical market volatility."
        )


# ============================================================
# 10. PAGE 3 - AI PREDICTIONS
# ============================================================

def show_predictions():

    st.subheader("AI Stock Predictions")

    st.caption(
        "Compare AI model predictions with "
        "actual historical stock prices."
    )

    prediction_file = OUTPUTS / "predictions.csv"
    metrics_file = OUTPUTS / "metrics.json"
    garch_file = OUTPUTS / "garch_forecast.csv"

    # --------------------------------------------------------
    # A. ACTUAL VS PREDICTED PRICES
    # --------------------------------------------------------

    if prediction_file.exists():

        try:

            pred = pd.read_csv(prediction_file)

            required = {"Date", "Actual"}

            if (
                not pred.empty
                and required.issubset(pred.columns)
            ):

                pred["Date"] = pd.to_datetime(
                    pred["Date"],
                    errors="coerce"
                )

                pred = (
                    pred.dropna(subset=["Date"])
                    .sort_values("Date")
                )

                models = {
                    "LSTM": "LSTM",
                    "Naive": "Naive",
                    "LinearRegression": "Linear Regression"
                }

                available_models = [
                    model
                    for model in models
                    if model in pred.columns
                ]

                if available_models and not pred.empty:

                    st.markdown(
                        "### 1. Actual vs Predicted Price"
                    )

                    selected_model = st.selectbox(
                        "Choose a prediction model",
                        available_models,
                        format_func=lambda x: models[x]
                    )

                    # Display only two lines at a time.

                    recent = pred.tail(90).copy()

                    recent["Actual"] = pd.to_numeric(
                        recent["Actual"],
                        errors="coerce"
                    )

                    recent[selected_model] = pd.to_numeric(
                        recent[selected_model],
                        errors="coerce"
                    )

                    fig = go.Figure()

                    fig.add_trace(
                        go.Scatter(
                            x=recent["Date"],
                            y=recent["Actual"],
                            mode="lines",
                            name="Actual Price",
                            line=dict(
                                color=WHITE,
                                width=3
                            )
                        )
                    )

                    fig.add_trace(
                        go.Scatter(
                            x=recent["Date"],
                            y=recent[selected_model],
                            mode="lines",
                            name=models[selected_model],
                            line=dict(
                                color=BLUE,
                                width=3
                            )
                        )
                    )

                    fig.update_layout(
                        title="Actual Price vs Model Prediction",
                        xaxis_title="Date",
                        yaxis_title="Price (₹)"
                    )

                    display_chart(fig, 420)

                    last = recent.iloc[-1]

                    actual = numeric(last["Actual"])

                    predicted = numeric(
                        last[selected_model]
                    )

                    error = abs(actual - predicted)

                    a, b, c = st.columns(3)

                    with a:

                        card(
                            "Actual Historical Price",
                            money(actual),
                            "Last observed test price."
                        )

                    with b:

                        card(
                            "Predicted Price",
                            money(predicted),
                            models[selected_model]
                        )

                    with c:

                        card(
                            "Prediction Error",
                            money(error),
                            "Absolute difference between "
                            "actual and predicted price."
                        )

                    notice(
                        "White line = actual price. "
                        "Blue line = predicted price. "
                        "Closer lines indicate smaller "
                        "prediction errors."
                    )

                    st.caption(
                        "Showing the last 90 available "
                        "historical test observations."
                    )

                else:

                    notice(
                        "No valid prediction models "
                        "were found."
                    )

            else:

                notice(
                    "The prediction file is empty "
                    "or missing required columns."
                )

        except (
            OSError,
            ValueError,
            KeyError,
            pd.errors.ParserError
        ) as error:

            notice(
                f"Prediction file error: {error}"
            )

    else:

        notice(
            "Prediction results are unavailable. "
            "Run python train_models.py if needed."
        )

    # --------------------------------------------------------
    # B. MODEL PERFORMANCE
    # --------------------------------------------------------

    st.markdown("### 2. Which Model Performed Best?")

    if metrics_file.exists():

        try:

            with open(
                metrics_file,
                encoding="utf-8"
            ) as file:

                metrics = json.load(file)

            rows = []

            model_names = {
                "LSTM": "LSTM",
                "Naive": "Naive",
                "LinearRegression": "Linear Regression",
                "RandomForest": "Random Forest"
            }

            if isinstance(metrics, dict):

                for model, values in metrics.items():

                    if not isinstance(values, dict):
                        continue

                    mae = numeric(
                        values.get("MAE")
                    )

                    rmse = numeric(
                        values.get("RMSE")
                    )

                    accuracy = numeric(
                        values.get("Direction_Accuracy")
                    )

                    if not np.isfinite(accuracy):

                        accuracy = numeric(
                            values.get(
                                "Next_Day_Direction_Accuracy"
                            )
                        )

                    if any(
                        np.isfinite(value)
                        for value in (
                            mae,
                            rmse,
                            accuracy
                        )
                    ):

                        rows.append({
                            "Model": model_names.get(
                                model,
                                model
                            ),
                            "Average Error (₹)": mae,
                            "RMSE (₹)": rmse,
                            "Direction Accuracy (%)": (
                                accuracy * 100
                                if np.isfinite(accuracy)
                                else np.nan
                            )
                        })

            if rows:

                scores = pd.DataFrame(rows)

                valid = scores.dropna(
                    subset=["Average Error (₹)"]
                )

                if not valid.empty:

                    valid = valid.sort_values(
                        "Average Error (₹)"
                    )

                    best = valid.iloc[0]

                    card(
                        "Model with Lowest Average Error",
                        best["Model"],
                        (
                            "Average prediction error: "
                            + money(best["Average Error (₹)"])
                        )
                    )

                    colors = [
                        GREEN if i == 0 else BLUE
                        for i in range(len(valid))
                    ]

                    fig = go.Figure()

                    fig.add_trace(
                        go.Bar(
                            x=valid["Model"],
                            y=valid["Average Error (₹)"],
                            marker_color=colors,
                            text=[
                                f"₹{value:.2f}"
                                for value in valid[
                                    "Average Error (₹)"
                                ]
                            ],
                            textposition="outside",
                            textfont=dict(
                                color=WHITE,
                                size=14
                            )
                        )
                    )

                    fig.update_layout(
                        title="Average Prediction Error",
                        xaxis_title="Model",
                        yaxis_title="Error (₹)",
                        showlegend=False
                    )

                    max_error = valid[
                        "Average Error (₹)"
                    ].max()

                    fig.update_yaxes(
                        range=[
                            0,
                            max(1, max_error * 1.25)
                        ]
                    )

                    display_chart(fig, 390)

                    notice(
                        "Smaller bars mean lower "
                        "prediction errors. The green "
                        "bar represents the model with "
                        "the lowest average error."
                    )

                st.markdown("#### Model Comparison Table")

                st.dataframe(
                    scores.round(2),
                    use_container_width=True,
                    hide_index=True
                )

                st.caption(
                    "Average Error (MAE): lower is better."
                )

                st.caption(
                    "RMSE: lower is better."
                )

                st.caption(
                    "Direction Accuracy: higher is better."
                )

                accuracy_scores = scores.dropna(
                    subset=["Direction Accuracy (%)"]
                )

                if not accuracy_scores.empty:

                    best_direction = accuracy_scores.loc[
                        accuracy_scores[
                            "Direction Accuracy (%)"
                        ].idxmax()
                    ]

                    card(
                        "Highest Direction Accuracy",
                        best_direction["Model"],
                        (
                            f"{best_direction['Direction Accuracy (%)']:.2f}% "
                            "of directions predicted correctly "
                            "according to the saved metrics."
                        )
                    )

                st.caption(
                    "These are historical evaluation results. "
                    "They do not guarantee future accuracy."
                )

            else:

                notice(
                    "No readable model metrics were found."
                )

        except (
            OSError,
            ValueError,
            TypeError,
            KeyError
        ) as error:

            notice(
                f"Model metrics error: {error}"
            )

    else:

        notice(
            "Model evaluation results are unavailable."
        )

    # --------------------------------------------------------
    # C. GARCH VOLATILITY FORECAST
    # --------------------------------------------------------

    st.markdown("### 3. Estimated Market Risk")

    if garch_file.exists():

        try:

            garch = pd.read_csv(garch_file)

            required = {
                "Date",
                "Forecast_Daily_Vol_Pct"
            }

            if required.issubset(garch.columns):

                garch["Date"] = pd.to_datetime(
                    garch["Date"],
                    errors="coerce"
                )

                garch["Forecast_Daily_Vol_Pct"] = (
                    pd.to_numeric(
                        garch["Forecast_Daily_Vol_Pct"],
                        errors="coerce"
                    )
                )

                garch = (
                    garch.dropna(
                        subset=[
                            "Date",
                            "Forecast_Daily_Vol_Pct"
                        ]
                    )
                    .sort_values("Date")
                )

                if not garch.empty:

                    simple_line(
                        garch["Date"],
                        garch["Forecast_Daily_Vol_Pct"],
                        "Historical GARCH Risk Forecast",
                        "Daily Volatility (%)",
                        GOLD,
                        380
                    )

                    latest_vol = numeric(
                        garch.iloc[-1][
                            "Forecast_Daily_Vol_Pct"
                        ]
                    )

                    card(
                        "Latest Saved Volatility Forecast",
                        f"{latest_vol:.2f}%",
                        "Estimated daily price fluctuation "
                        "from the GARCH model."
                    )

                    notice(
                        "Higher values indicate larger "
                        "expected price fluctuations. "
                        "Lower values indicate smaller "
                        "expected fluctuations."
                    )

                    st.caption(
                        "GARCH estimates volatility, "
                        "not whether the price will rise "
                        "or fall. These are historical forecasts."
                    )

                else:

                    notice(
                        "No valid GARCH forecast values."
                    )

            else:

                notice(
                    "GARCH forecast columns are missing."
                )

        except (
            OSError,
            ValueError,
            pd.errors.ParserError
        ) as error:

            notice(
                f"GARCH forecast error: {error}"
            )

    else:

        notice(
            "GARCH forecast results are unavailable."
        )


# ============================================================
# 11. PAGE 4 - HISTORICAL DATA
# ============================================================

def show_historical_data():

    st.subheader("Historical Stock Data")

    st.caption(
        "Explore and download the historical dataset."
    )

    a, b, c = st.columns(3)

    with a:

        card(
            "Total Records",
            f"{len(df):,}",
            "Number of available historical records."
        )

    with b:

        card(
            "First Date",
            f"{df['Date'].min():%d %b %Y}",
            "Starting date of the dataset."
        )

    with c:

        card(
            "Last Date",
            f"{df['Date'].max():%d %b %Y}",
            "Ending date of the dataset."
        )

    st.markdown("### Stock Price Records")

    columns = [
        column
        for column in [
            "Date",
            "Price",
            "Trend",
            "Risk_Regime"
        ]
        if column in view.columns
    ]

    display_data = (
        view[columns]
        .sort_values("Date", ascending=False)
        .copy()
    )

    display_data["Date"] = (
        display_data["Date"].dt.strftime("%d %b %Y")
    )

    display_data["Price"] = (
        display_data["Price"].round(2)
    )

    display_data = display_data.rename(
        columns={
            "Price": "Stock Price (₹)",
            "Risk_Regime": "Risk Level"
        }
    )

    st.dataframe(
        display_data,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download Historical Data",
        data=view.to_csv(index=False).encode("utf-8"),
        file_name="marketpulse_historical_data.csv",
        mime="text/csv"
    )


# ============================================================
# 12. PAGE NAVIGATION
# ============================================================

if page == PAGES[0]:

    show_dashboard()

elif page == PAGES[1]:

    show_analytics()

elif page == PAGES[2]:

    show_predictions()

elif page == PAGES[3]:

    show_historical_data()


# ============================================================
# 13. FOOTER
# ============================================================

st.divider()

st.caption(
    "Historical research only. "
    "The unscaled Last field is used as a price proxy. "
    "Not live market data or investment advice."
)
