
import os
from html import escape

import requests
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go


from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="MarketPulse AI",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==================================================
# LAVENDER CLOUD THEME
# ==================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

.stApp {
    background:
        radial-gradient(
            ellipse at 95% 0%,
            #EDE3FF 0%,
            transparent 45%
        ),
        radial-gradient(
            ellipse at 0% 90%,
            #E9E4FA 0%,
            transparent 40%
        ),
        #F5F3FC;

    color: #30234B;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

[data-testid="stMain"] {
    background: transparent;
}

[data-testid="stHeader"] {
    background: rgba(245,243,252,0.92);
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1550px;
}

[data-testid="stMain"] h1 {
    color: #30234B !important;
    font-size: 2.5rem;
    font-weight: 800;
    letter-spacing: -1px;
}

[data-testid="stMain"] h2,
[data-testid="stMain"] h3,
[data-testid="stMain"] h4,
[data-testid="stMain"] h5 {
    color: #40305F !important;
    font-weight: 700;
}

[data-testid="stMain"] p,
[data-testid="stMain"] label {
    color: #625477;
}

/* SIDEBAR */

[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #FFFFFF,
        #F0EAFB
    );

    border-right: 1px solid #E3DAF3;
}

[data-testid="stSidebar"] h1 {
    color: #6941B5 !important;
    font-size: 1.8rem;
    font-weight: 800;
}

[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label {
    color: #625477 !important;
}

/* NAVIGATION */

[data-testid="stSidebar"] [role="radiogroup"] {
    gap: 6px;
}

[data-testid="stSidebar"] [role="radiogroup"] label {
    padding: 12px 14px;
    border-radius: 12px;
    transition: all 0.2s ease;
}

[data-testid="stSidebar"] [role="radiogroup"] label:hover {
    background: #F0E8FF;
}

[data-testid="stSidebar"] [role="radiogroup"]
label:has(input:checked) {
    background: linear-gradient(
        110deg,
        #E8DFFF,
        #F1E8FC
    );

    border: 1px solid #D7C6F5;
}

[data-testid="stSidebar"] [role="radiogroup"]
label:has(input:checked) p {
    color: #6941B5 !important;
    font-weight: 700;
}

/* METRIC CARDS */

[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #E7DFF4;
    border-radius: 18px;
    padding: 20px;
    min-height: 120px;

    box-shadow:
        0 5px 18px rgba(76,49,120,0.06);

    transition: all 0.25s ease;
}

[data-testid="stMetric"]:hover {
    transform: translateY(-3px);

    box-shadow:
        0 8px 22px rgba(76,49,120,0.12);

    border-color: #BCA6E8;
}

[data-testid="stMetricLabel"] * {
    color: #6E6086 !important;
    font-weight: 600;
}

[data-testid="stMetricValue"] * {
    color: #30234B !important;
    font-weight: 750;
    font-size: 1.7rem;
}

[data-testid="stColumn"]:nth-child(1)
[data-testid="stMetric"] {
    background: linear-gradient(
        145deg,
        #F0E8FF,
        #FAF7FF
    );

    border-color: #DED0F7;
}

[data-testid="stColumn"]:nth-child(2)
[data-testid="stMetric"] {
    background: linear-gradient(
        145deg,
        #E3F3EB,
        #F6FCF8
    );

    border-color: #CFE7DA;
}

[data-testid="stColumn"]:nth-child(3)
[data-testid="stMetric"] {
    background: linear-gradient(
        145deg,
        #E5EDFF,
        #F7F9FF
    );

    border-color: #D3DFF6;
}

[data-testid="stColumn"]:nth-child(4)
[data-testid="stMetric"] {
    background: linear-gradient(
        145deg,
        #FCE8E8,
        #FFF7F6
    );

    border-color: #F0D6DA;
}

/* BUTTONS */

.stButton > button,
.stDownloadButton > button {
    background: linear-gradient(
        110deg,
        #7952C7,
        #946DD7
    );

    color: #FFFFFF !important;
    border: none;
    border-radius: 11px;
    padding: 10px 20px;
    font-weight: 600;

    box-shadow:
        0 4px 12px rgba(121,82,199,0.20);

    transition: all 0.2s ease;
}

.stButton > button p,
.stDownloadButton > button p {
    color: #FFFFFF !important;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background: linear-gradient(
        110deg,
        #6941B5,
        #7952C7
    );

    transform: translateY(-2px);
}

/* INPUTS */

[data-baseweb="select"] > div {
    background: #FFFFFF !important;
    color: #40305F !important;
    border-color: #DDD3ED !important;
    border-radius: 10px;
}

[data-baseweb="select"] span {
    color: #40305F !important;
}

[data-testid="stTextInput"] input,
[data-testid="stDateInput"] input {
    background-color: #FFFFFF !important;
    color: #40305F !important;
    border-radius: 10px;
}

[data-testid="stCaptionContainer"] p {
    color: #807392 !important;
}

/* CHARTS */

[data-testid="stPlotlyChart"] {
    background: #FFFFFF;
    border: 1px solid #E5DFF5;
    border-radius: 18px;
    overflow: hidden;

    box-shadow:
        0 5px 18px rgba(76,49,120,0.05);
}

[data-testid="stDataFrame"] {
    border: 1px solid #E3DAF3;
    border-radius: 14px;
    overflow: hidden;
}

[data-testid="stExpander"] {
    background: #FFFFFF;
    border: 1px solid #E3DAF3;
    border-radius: 12px;
}

[data-testid="stProgress"] > div > div {
    background: #E9E0F8;
}

[data-testid="stProgress"] > div > div > div {
    background: linear-gradient(
        90deg,
        #7952C7,
        #B29AE8
    ) !important;
}

hr {
    border-color: #E5DDF2 !important;
}

/* HEADER */

.cloud-header {
    margin-bottom: 24px;
}

.cloud-brand {
    color: #7952C7;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 3px;
    margin-bottom: 8px;
}

.cloud-title {
    color: #30234B;
    font-size: 36px;
    font-weight: 800;
    letter-spacing: -1px;
}

.cloud-subtitle {
    color: #807392;
    font-size: 15px;
    margin-top: 5px;
}

/* PRICE BANNER */

.cloud-hero {
    background: linear-gradient(
        115deg,
        #E1D4FC,
        #EDE3FF,
        #F5ECFC
    );

    border: 1px solid #D9C8F5;
    border-radius: 24px;
    padding: 30px;
    margin-bottom: 20px;

    position: relative;
    overflow: hidden;

    box-shadow:
        0 8px 25px rgba(121,82,199,0.09);
}

.cloud-hero::after {
    content: "";
    position: absolute;

    width: 240px;
    height: 240px;

    right: -40px;
    top: -70px;

    border-radius: 50%;
    border: 2px solid rgba(121,82,199,0.10);

    box-shadow:
        0 0 0 25px rgba(121,82,199,0.06),
        0 0 0 50px rgba(121,82,199,0.04);

    pointer-events: none;
}

.hero-content {
    position: relative;
    z-index: 1;
}

.hero-label {
    color: #75609B;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 2px;
}

.hero-name {
    color: #55416F;
    font-size: 21px;
    font-weight: 600;
    margin-top: 12px;
}

.hero-price {
    color: #3D2867;
    font-size: 46px;
    font-weight: 800;
    margin-top: 4px;
}

.section-label {
    color: #7952C7;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 2px;
    margin-top: 12px;
    margin-bottom: 6px;
}

::-webkit-scrollbar {
    width: 8px;
}

::-webkit-scrollbar-track {
    background: #F5F3FC;
}

::-webkit-scrollbar-thumb {
    background: #C4B0E8;
    border-radius: 10px;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# BACKEND CONNECTION
# ==================================================

API_BASE = os.getenv(
    "API_BASE",
    "http://127.0.0.1:8000"
).rstrip("/")


@st.cache_data(ttl=300, show_spinner=False)
def api(endpoint, symbol=None):

    params = {"symbol": symbol} if symbol else {}

    response = requests.get(
        API_BASE + endpoint,
        params=params,
        timeout=45
    )

    response.raise_for_status()

    return response.json()


# ==================================================
# COMMON FUNCTIONS
# ==================================================

def number(value):

    try:

        value = float(value)

        if not np.isfinite(value):
            return None

        return value

    except (TypeError, ValueError):

        return None


def format_percent(value):

    value = number(value)

    if value is None:
        return "N/A"

    return f"{value:+.2f}%"


def section(label, title):

    st.markdown(
        f'<div class="section-label">'
        f'{escape(label.upper())}'
        '</div>',
        unsafe_allow_html=True
    )

    st.subheader(title)


def status_card(label, value, description, color, background):

    st.markdown(
        f'<div style="background:{background};'
        f'border:1px solid {color}44;'
        'border-radius:18px;padding:24px;">'

        f'<div style="color:{color};'
        'font-size:12px;font-weight:700;'
        'letter-spacing:1px;">'
        f'{escape(str(label))}'
        '</div>'

        f'<div style="color:{color};'
        'font-size:32px;font-weight:800;'
        'margin-top:6px;">'
        f'{escape(str(value))}'
        '</div>'

        f'<div style="color:{color};'
        'font-size:13px;margin-top:6px;">'
        f'{escape(str(description))}'
        '</div>'

        '</div>',
        unsafe_allow_html=True
    )


# ==================================================
# CHART CONFIGURATION
# ==================================================

CHART_COLORS = [
    "#7952C7",
    "#4F83CC",
    "#36A58A",
    "#E58BA3",
    "#D99A42",
    "#A78BDB"
]


def display_chart(fig, height=400):

    fig.update_layout(

        template="plotly_white",

        height=height,

        paper_bgcolor="#FFFFFF",

        plot_bgcolor="#FFFFFF",

        font=dict(
            family="DM Sans, Arial",
            color="#55416F",
            size=13
        ),

        title_font=dict(
            color="#30234B",
            size=19
        ),

        colorway=CHART_COLORS,

        legend=dict(
            orientation="h",
            bgcolor="rgba(0,0,0,0)",
            font=dict(color="#625477")
        ),

        margin=dict(
            l=40,
            r=30,
            t=65,
            b=40
        ),

        hoverlabel=dict(
            bgcolor="#F0E8FF",
            bordercolor="#BCA6E8",
            font_color="#30234B"
        )
    )

    fig.update_xaxes(
        gridcolor="#F0EAF7",
        linecolor="#E5DDF2",
        zerolinecolor="#E5DDF2",
        tickfont=dict(color="#807392")
    )

    fig.update_yaxes(
        gridcolor="#F0EAF7",
        linecolor="#E5DDF2",
        zerolinecolor="#E5DDF2",
        tickfont=dict(color="#807392")
    )

    st.plotly_chart(
        fig,
        width="stretch",
        theme=None
    )


def line_chart(frame, columns, title, height=400):

    fig = go.Figure()

    available = [
        column
        for column in columns
        if column in frame.columns
    ]

    if not available:

        st.info("Chart data is unavailable.")

        return

    for i, column in enumerate(available):

        fig.add_trace(
            go.Scatter(
                x=frame["Date"],
                y=frame[column],
                mode="lines",
                name=column,
                line=dict(
                    color=CHART_COLORS[
                        i % len(CHART_COLORS)
                    ],
                    width=2.8
                )
            )
        )

    fig.update_layout(title=title)

    display_chart(fig, height)


# ==================================================
# SIDEBAR
# ==================================================

st.sidebar.title("MarketPulse AI")

st.sidebar.caption(
    "Intelligent Market Analytics"
)

st.sidebar.divider()

st.sidebar.markdown("### Workspace")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Market Analysis",
        "AI Predictions",
        "History",
        "AI Chatbot",],
    label_visibility="collapsed"
)

st.sidebar.divider()

st.sidebar.markdown("### Market Selection")


if st.sidebar.button(
    "Refresh Market Data",
    width="stretch"
):

    api.clear()
    st.cache_data.clear()
    st.session_state.pop("simple_forecast_result", None)
    st.session_state.pop("daily_result", None)

    for key in [
        "overview",
        "failed",
        "forecast_result"
    ]:

        st.session_state.pop(key, None)

    st.rerun()


# ==================================================
# LOAD AVAILABLE MARKET ASSETS
# ==================================================

try:

    assets = api("/market/assets")["assets"]

except Exception as error:

    st.error(
        "Unable to connect to the market server."
    )

    st.caption(
        "Start the FastAPI backend on port 8000."
    )

    st.write(str(error))

    st.stop()


category = st.sidebar.selectbox(
    "Market Category",
    ["All Assets", "Stocks", "Commodities"]
)

if category == "Stocks":

    filtered = {
        asset_name: ticker
        for asset_name, ticker in assets.items()
        if ticker.endswith(".NS")
    }

elif category == "Commodities":

    filtered = {
        asset_name: ticker
        for asset_name, ticker in assets.items()
        if ticker.endswith("=F")
    }

else:

    filtered = assets

if not filtered:

    st.warning("No supported assets available.")
    st.stop()

name = st.sidebar.selectbox(
    "Select Market Asset",
    list(filtered.keys()),
    key=f"selected_asset_{category}"
)

symbol = filtered[name]

st.sidebar.divider()

st.sidebar.caption(
    f"Supported assets: {len(assets)}"
)

st.sidebar.caption(
    "Market source: Yahoo Finance"
)


# ==================================================
# PAGE HEADER
# ==================================================

page_titles = {
    "AI Chatbot": "MarketPulse AI Assistant",

    "Dashboard": "Market Overview",

    "Market Analysis": "Market Intelligence",

    "AI Predictions": "Predictive Analytics",

    "History": "Historical Performance"
}


page_descriptions = {
    "AI Chatbot": "Intelligent financial and market analytics assistant",

    "Dashboard":
        "Explore market prices, trends and financial insights.",

    "Market Analysis":
        "Understand market movements using technical indicators.",

    "AI Predictions":
        "Forecast future market prices and volatility.",

    "History":
        "Explore historical market performance."
}


st.markdown(
    '<div class="cloud-header">'

    '<div class="cloud-brand">'
    'MARKETPULSE AI'
    '</div>'

    f'<div class="cloud-title">'
    f'{escape(page_titles[page])}'
    '</div>'

    f'<div class="cloud-subtitle">'
    f'{escape(page_descriptions[page])}'
    '</div>'

    '</div>',
    unsafe_allow_html=True
)


# ==================================================
# LOAD SELECTED ASSET DATA
# ==================================================

try:

    with st.spinner(
        f"Loading {name} market data..."
    ):

        data = api(
            "/market/analysis",
            symbol
        )

        df = pd.DataFrame(
            api(
                "/market/history",
                symbol
            )["data"]
        )

        if df.empty:

            raise ValueError(
                "No historical data available."
            )

        df["Date"] = pd.to_datetime(
            df["Date"].astype(str).str[:10],
            errors="coerce"
        )

        for column in df.columns:

            if column != "Date":

                df[column] = pd.to_numeric(
                    df[column],
                    errors="coerce"
                )

        df = (
            df.dropna(
                subset=["Date", "Close"]
            )
            .sort_values("Date")
            .drop_duplicates(
                subset=["Date"],
                keep="last"
            )
            .reset_index(drop=True)
        )

        if df.empty:

            raise ValueError(
                "No valid historical market records."
            )

except Exception as error:

    st.error(
        "Unable to retrieve market data."
    )

    st.write(str(error))

    st.stop()


st.caption(
    f"{name} | {symbol} | "
    f"{data.get('currency', '')} | "
    f"{data.get('unit', '')} | "
    f"Data date: {data.get('data_date', 'N/A')}"
)


# ==================================================
# CURRENCY FORMAT
# ==================================================

def money(value):

    value = number(value)

    if value is None:

        return "N/A"

    prefix = {

        "INR": "₹",

        "USD": "$",

        "POINTS": ""

    }.get(
        data.get("currency"),
        ""
    )

    return f"{prefix}{value:,.2f}"


def percent(value):

    value = number(value)

    if value is None:

        return "N/A"

    return f"{value:.2f}%"


# ==================================================
# FEATURED PRICE BANNER
# ==================================================

def show_price_hero():

    change = number(
        data.get("change_percent")
    )

    if change is None:

        color = "#75678F"

    elif change >= 0:

        color = "#267451"

    else:

        color = "#A34C65"

    st.markdown(
        '<div class="cloud-hero">'

        '<div class="hero-content">'

        '<div class="hero-label">'
        'LATEST MARKET PRICE'
        '</div>'

        f'<div class="hero-name">'
        f'{escape(name)}'
        '</div>'

        f'<div class="hero-price">'
        f'{escape(money(data.get("price")))}'
        '</div>'

        f'<div style="color:{color};'
        'font-size:16px;font-weight:700;'
        'margin-top:6px;">'
        f'{format_percent(change)} daily change'
        '</div>'

        '</div>'

        '</div>',
        unsafe_allow_html=True
    )


# ==================================================
# PRICE METRICS
# ==================================================

def show_price_cards():

    a, b, c, d = st.columns(4)

    a.metric(
        "Latest Price",
        money(data.get("price")),
        format_percent(
            data.get("change_percent")
        )
    )

    b.metric(
        "Previous Close",
        money(data.get("previous_close"))
    )

    c.metric(
        "Day High",
        money(data.get("day_high"))
    )

    d.metric(
        "Day Low",
        money(data.get("day_low"))
    )

    a, b, c, d = st.columns(4)

    a.metric(
        "52-Week High",
        money(data.get("year_high"))
    )

    b.metric(
        "52-Week Low",
        money(data.get("year_low"))
    )

    c.metric(
        "Market Trend",
        data.get("trend") or "N/A"
    )

    d.metric(
        "Risk Level",
        data.get("risk") or "N/A"
    )


# ==================================================
# 52-WEEK PRICE POSITION
# ==================================================

def show_price_position():

    section(
        "Price intelligence",
        "52-Week Price Position"
    )

    low = number(data.get("year_low"))

    high = number(data.get("year_high"))

    price = number(data.get("price"))

    if (
        low is None
        or high is None
        or price is None
        or high <= low
    ):

        st.info(
            "Price range is unavailable."
        )

        return

    position = float(
        np.clip(
            (price - low) / (high - low),
            0,
            1
        )
    )

    if position >= 0.75:

        level = "Near Yearly High"

        color = "#A34C65"

    elif position <= 0.25:

        level = "Near Yearly Low"

        color = "#267451"

    else:

        level = "Mid-Range"

        color = "#98661D"

    a, b = st.columns(2)

    a.caption(
        f"52-Week Low: {money(low)}"
    )

    b.caption(
        f"52-Week High: {money(high)}"
    )

    st.progress(position)

    st.markdown(
        f'<div style="color:{color};'
        'font-size:18px;font-weight:700;">'
        f'{level}'
        '</div>',
        unsafe_allow_html=True
    )

    st.caption(
        f"Current price position: "
        f"{position * 100:.2f}% "
        "of the yearly range."
    )

    st.caption(
        "Price position alone does not determine "
        "whether an asset is overvalued or undervalued."
    )


# ==================================================
# BUY / SELL / HOLD SIGNAL
# ==================================================

SIGNAL_COLORS = {

    "BUY": "#267451",

    "SELL": "#A34C65",

    "HOLD": "#98661D"
}


SIGNAL_BACKGROUNDS = {

    "BUY": "#E2F2E9",

    "SELL": "#FCE7E5",

    "HOLD": "#FFF0D7"
}


def show_signal():

    section(
        "Decision intelligence",
        "Market Decision Signal"
    )

    signal = str(
        data.get("signal") or "N/A"
    ).upper()

    color = SIGNAL_COLORS.get(
        signal,
        "#75678F"
    )

    background = SIGNAL_BACKGROUNDS.get(
        signal,
        "#EEE8F6"
    )

    a, b = st.columns([1, 2])

    with a:

        status_card(
            "MARKET SIGNAL",
            signal,
            "Experimental technical analysis",
            color,
            background
        )

        st.caption(
            f"Indicator Score: "
            f"{data.get('signal_score', 'N/A')}"
        )

    with b:

        st.markdown(
            "#### Reasons Behind the Signal"
        )

        reasons = data.get("reasons") or []

        if isinstance(reasons, str):

            reasons = [reasons]

        if not reasons:

            st.caption(
                "No additional reasons available."
            )

        for reason in reasons:

            st.write("• " + str(reason))


def signal_color(value):

    color = SIGNAL_COLORS.get(
        value,
        "#75678F"
    )

    background = SIGNAL_BACKGROUNDS.get(
        value,
        "#EEE8F6"
    )

    return (
        f"color:{color};"
        f"background-color:{background};"
        "font-weight:bold;"
    )


# ==================================================
# PAGE 1 - DASHBOARD
# ==================================================

def show_dashboard():

    show_price_hero()

    section(
        "Market snapshot",
        "Key Market Indicators"
    )

    show_price_cards()

    st.divider()

    left, right = st.columns([2, 1])

    with left:

        line_chart(
            df,
            ["Close"],
            "Market Price Performance",
            420
        )

    with right:

        st.markdown("#### Market Snapshot")

        st.metric(
            "Market Trend",
            data.get("trend") or "N/A"
        )

        st.metric(
            "Market Movement",
            data.get("movement") or "N/A"
        )

        st.metric(
            "Annualized Volatility",
            percent(data.get("volatility"))
        )

    st.divider()

    show_price_position()

    st.divider()

    show_signal()

    st.divider()

    section(
        "Market explorer",
        "Stocks & Commodities"
    )

    st.caption(
        "Compare market prices, trends and signals "
        "across all supported assets."
    )

    if st.button("Load All Market Prices"):

        rows = []

        failed = []

        progress = st.progress(0)

        status = st.empty()

        for i, (asset_name, ticker) in enumerate(
            assets.items()
        ):

            status.caption(
                f"Analysing {asset_name}..."
            )

            try:

                item = api(
                    "/market/analysis",
                    ticker
                )

                rows.append({

                    "Asset": asset_name,

                    "Price": number(
                        item.get("price")
                    ),

                    "Currency":
                        item.get("currency", ""),

                    "Change (%)": number(
                        item.get("change_percent")
                    ),

                    "Day High": number(
                        item.get("day_high")
                    ),

                    "Day Low": number(
                        item.get("day_low")
                    ),

                    "Trend":
                        item.get("trend") or "N/A",

                    "Risk":
                        item.get("risk") or "N/A",

                    "Signal":
                        item.get("signal") or "N/A",

                    "Data Date":
                        item.get("data_date", "N/A")
                })

            except Exception:

                failed.append(asset_name)

            progress.progress(
                (i + 1) / len(assets)
            )

        status.empty()

        st.session_state["overview"] = rows

        st.session_state["failed"] = failed

        if rows:

            st.success(
                f"Successfully analysed "
                f"{len(rows)} market assets."
            )

    if st.session_state.get("overview"):

        table = pd.DataFrame(
            st.session_state["overview"]
        )

        for column in [
            "Price",
            "Change (%)",
            "Day High",
            "Day Low"
        ]:

            table[column] = pd.to_numeric(
                table[column],
                errors="coerce"
            )

        a, b, c, d = st.columns(4)

        a.metric(
            "Analysed Assets",
            len(table)
        )

        b.metric(
            "BUY Signals",
            int(
                (table["Signal"] == "BUY").sum()
            )
        )

        c.metric(
            "SELL Signals",
            int(
                (table["Signal"] == "SELL").sum()
            )
        )

        d.metric(
            "HOLD Signals",
            int(
                (table["Signal"] == "HOLD").sum()
            )
        )

        st.divider()

        a, b = st.columns(2)

        with a:

            gainers = table[
                table["Change (%)"] > 0
            ].nlargest(
                5,
                "Change (%)"
            )

            fig = go.Figure(
                go.Bar(
                    x=gainers["Change (%)"],
                    y=gainers["Asset"],
                    orientation="h",
                    marker_color="#36A58A"
                )
            )

            fig.update_layout(
                title="Top Market Gainers (%)",
                yaxis=dict(
                    autorange="reversed"
                )
            )

            display_chart(fig, 340)

        with b:

            losers = table[
                table["Change (%)"] < 0
            ].nsmallest(
                5,
                "Change (%)"
            )

            fig = go.Figure(
                go.Bar(
                    x=losers["Change (%)"],
                    y=losers["Asset"],
                    orientation="h",
                    marker_color="#D97591"
                )
            )

            fig.update_layout(
                title="Top Market Losers (%)",
                yaxis=dict(
                    autorange="reversed"
                )
            )

            display_chart(fig, 340)

        st.markdown("#### Market Watchlist")

        a, b = st.columns(2)

        search = a.text_input(
            "Search Asset",
            placeholder="Search stocks or commodities"
        )

        signal_filter = b.selectbox(
            "Filter by Signal",
            [
                "All",
                "BUY",
                "SELL",
                "HOLD",
                "N/A",
                "UNAVAILABLE"
            ]
        )

        view = table[
            table["Asset"].str.contains(
                search,
                case=False,
                regex=False
            )
        ].copy()

        if signal_filter != "All":

            view = view[
                view["Signal"] == signal_filter
            ]

        styled = (
            view.style.map(
                signal_color,
                subset=["Signal"]
            )
            .format(
                {
                    "Price": "{:,.2f}",
                    "Change (%)": "{:+.2f}%",
                    "Day High": "{:,.2f}",
                    "Day Low": "{:,.2f}"
                },
                na_rep="N/A"
            )
        )

        st.dataframe(
            styled,
            hide_index=True,
            width="stretch"
        )

        st.download_button(
            "Download Market Report",
            table.to_csv(index=False),
            file_name="market_report.csv",
            mime="text/csv"
        )

    if st.session_state.get("failed"):

        st.warning(
            "Unavailable assets: "
            + ", ".join(
                st.session_state["failed"]
            )
        )


# ==================================================
# PAGE 2 - MARKET ANALYSIS
# ==================================================

def show_market_analysis():

    show_price_hero()

    show_price_cards()

    st.divider()

    section(
        "Technical analysis",
        "Interactive Candlestick Chart"
    )

    period = st.radio(
        "Time Period",
        [
            "1 Month",
            "3 Months",
            "6 Months",
            "1 Year"
        ],
        horizontal=True,
        index=3
    )

    days = {

        "1 Month": 30,

        "3 Months": 90,

        "6 Months": 180,

        "1 Year": 365

    }[period]

    view = df[
        df["Date"] >= (
            df["Date"].max()
            - pd.Timedelta(days=days)
        )
    ].copy()

    required = [
        "Open",
        "High",
        "Low",
        "Close"
    ]

    if all(
        column in view.columns
        for column in required
    ):

        fig = go.Figure()

        fig.add_trace(
            go.Candlestick(
                x=view["Date"],
                open=view["Open"],
                high=view["High"],
                low=view["Low"],
                close=view["Close"],
                name="Market Price",
                increasing_line_color="#36A58A",
                decreasing_line_color="#D97591"
            )
        )

        for column, color, label in [

            ("SMA_20", "#D99A42", "SMA 20"),

            ("SMA_50", "#7952C7", "SMA 50")
        ]:

            if column in view.columns:

                fig.add_trace(
                    go.Scatter(
                        x=view["Date"],
                        y=view[column],
                        name=label,
                        line=dict(
                            color=color,
                            width=2
                        )
                    )
                )

        fig.update_layout(
            title=f"{name} Candlestick Analysis",
            xaxis_rangeslider_visible=False,
            yaxis_title=data.get("currency", "")
        )

        display_chart(fig, 500)

    else:

        line_chart(
            view,
            ["Close"],
            "Closing Price Analysis",
            450
        )

    st.divider()

    section(
        "Indicator intelligence",
        "Technical Indicators"
    )

    a, b, c = st.columns(3)

    rsi_value = number(
        data.get("rsi")
    )

    macd_value = number(
        data.get("macd")
    )

    a.metric(
        "Relative Strength Index",
        f"{rsi_value:.2f}"
        if rsi_value is not None
        else "N/A"
    )

    b.metric(
        "MACD",
        f"{macd_value:.2f}"
        if macd_value is not None
        else "N/A"
    )

    c.metric(
        "Annualized Volatility",
        percent(data.get("volatility"))
    )

    a, b = st.columns(2)

    with a:

        if "RSI" in view.columns:

            rsi = go.Figure()

            rsi.add_trace(
                go.Scatter(
                    x=view["Date"],
                    y=view["RSI"],
                    name="RSI",
                    line=dict(
                        color="#7952C7",
                        width=2.5
                    )
                )
            )

            rsi.add_hline(
                y=70,
                line_dash="dash",
                line_color="#D97591",
                annotation_text="Overbought"
            )

            rsi.add_hline(
                y=30,
                line_dash="dash",
                line_color="#36A58A",
                annotation_text="Oversold"
            )

            rsi.update_layout(
                title="Relative Strength Index",
                yaxis_range=[0, 100]
            )

            display_chart(rsi, 350)

    with b:

        line_chart(
            view,
            ["MACD", "MACD_SIGNAL"],
            "MACD Momentum",
            350
        )

    a, b = st.columns(2)

    with a:

        if "Volume" in view.columns:

            volume = go.Figure(
                go.Bar(
                    x=view["Date"],
                    y=view["Volume"],
                    marker_color="#A78BDB",
                    name="Volume"
                )
            )

            volume.update_layout(
                title="Trading Volume"
            )

            display_chart(volume, 350)

    with b:

        line_chart(
            view,
            ["Volatility"],
            "Historical Volatility (%)",
            350
        )

    st.divider()

    show_price_position()

    st.divider()

    show_signal()


# ==================================================
# LINEAR REGRESSION AND RANDOM FOREST
# ==================================================



# ==================================================
# GARCH VOLATILITY MODEL
# ==================================================



# ==================================================
# DISPLAY GARCH FORECAST RESULTS
# ==================================================



# ==================================================
# DISPLAY PRICE FORECAST RESULTS
# ==================================================



# ==================================================
# PAGE 3 - AI PREDICTIONS
# ==================================================



# ==================================================
# PAGE 4 - HISTORY
# ==================================================

def show_history():

    section(
        "Historical intelligence",
        f"{name} Market Records"
    )

    a, b, c = st.columns(3)

    a.metric(
        "Total Records",
        len(df)
    )

    b.metric(
        "Starting Date",
        df["Date"].min().strftime(
            "%d %b %Y"
        )
    )

    c.metric(
        "Ending Date",
        df["Date"].max().strftime(
            "%d %b %Y"
        )
    )

    st.divider()

    dates = st.date_input(
        "Select Date Range",

        value=(
            df["Date"].min().date(),
            df["Date"].max().date()
        ),

        min_value=df["Date"].min().date(),

        max_value=df["Date"].max().date(),

        key=f"history_dates_{symbol}"
    )

    if (
        not isinstance(dates, (tuple, list))
        or len(dates) != 2
    ):

        st.info(
            "Select both starting and ending dates."
        )

        return

    history = df.copy()

    history["Daily Change (%)"] = (
        history["Close"].pct_change()
        * 100
    )

    history = history[
        history["Date"].between(
            pd.Timestamp(dates[0]),
            pd.Timestamp(dates[1])
        )
    ].copy()

    if history.empty:

        st.warning(
            "No data in the selected date range."
        )

        return

    line_chart(
        history,
        ["Close"],
        "Historical Closing Prices",
        420
    )

    section(
        "Price statistics",
        "Historical Price Summary"
    )

    highest = (
        history["High"].max()
        if "High" in history.columns
        else history["Close"].max()
    )

    lowest = (
        history["Low"].min()
        if "Low" in history.columns
        else history["Close"].min()
    )

    a, b, c, d = st.columns(4)

    a.metric(
        "Highest Price",
        money(highest)
    )

    b.metric(
        "Lowest Price",
        money(lowest)
    )

    c.metric(
        "Average Close",
        money(history["Close"].mean())
    )

    d.metric(
        "Filtered Records",
        len(history)
    )

    st.divider()

    history = history.sort_values(
        "Date",
        ascending=False
    )

    history["Date"] = (
        history["Date"]
        .dt.strftime("%d %b %Y")
    )

    st.subheader(
        f"{name} Historical Market Data"
    )

    st.dataframe(
        history.round(2),
        hide_index=True,
        width="stretch"
    )

    st.download_button(
        "Download Historical Data",
        history.to_csv(index=False),
        file_name=f"{symbol}_history.csv",
        mime="text/csv"
    )


# ==================================================
# PAGE NAVIGATION
# ==================================================



# ==================================================
# UPDATED AI FORECASTING SYSTEM
# ==================================================

from forecasting import (
    train_forecast as run_price_model,
    calculate_garch as run_garch_model,
    daily_prediction_comparison as run_daily_comparison
)


@st.cache_data(ttl=300, show_spinner=False)
def load_training_data(ticker):

    response = requests.get(
        API_BASE + "/market/history",
        params={
            "symbol": ticker,
            "period": "5y"
        },
        timeout=60
    )

    response.raise_for_status()

    history = pd.DataFrame(
        response.json()["data"]
    )

    history["Date"] = pd.to_datetime(
        history["Date"].astype(str).str[:10],
        errors="coerce"
    )

    history["Close"] = pd.to_numeric(
        history["Close"],
        errors="coerce"
    )

    history = (
        history.dropna(subset=["Date", "Close"])
        .sort_values("Date")
        .drop_duplicates("Date")
        .reset_index(drop=True)
    )

    return history


@st.cache_data(ttl=3600, show_spinner=False)
def cached_price_forecast(prices, model, horizon):

    return run_price_model(
        prices, model, horizon
    )


@st.cache_data(ttl=3600, show_spinner=False)
def cached_garch_forecast(prices, horizon):

    return run_garch_model(
        prices, horizon
    )


@st.cache_data(ttl=3600, show_spinner=False)
def cached_daily_comparison(prices):

    return run_daily_comparison(prices)


def show_daily_results(training):

    st.subheader("Daily Prediction Comparison")

    st.write(
        "Compare the prices predicted by LSTM and "
        "Random Forest with the actual closing price."
    )

    target_date = training["Date"].iloc[-1]

    actual_price = float(
        training["Close"].iloc[-1]
    )

    st.caption(
        f"Comparison date: "
        f"{target_date.strftime('%d %B %Y')}"
    )

    st.info(
        "This comparison reconstructs a prediction "
        "using data before the selected session. "
        "It is not a prediction recorded before "
        "the market closed."
    )

    prices = tuple(
        training["Close"].astype(float)
    )

    key = (symbol, prices)

    if st.button(
        "Compare LSTM and Random Forest",
        key="daily_compare_button",
        width="stretch"
    ):

        try:

            with st.spinner(
                "Training both models. Please wait..."
            ):

                result = cached_daily_comparison(
                    prices
                )

                st.session_state["daily_result"] = {
                    "key": key,
                    "result": result
                }

        except Exception as error:

            st.error(str(error))

    saved = st.session_state.get("daily_result")

    if not saved or saved["key"] != key:

        return

    result = saved["result"]

    best = result.loc[
        result["Absolute Error"].idxmin()
    ]

    lstm = result.loc[
        result["Model"] == "LSTM"
    ].iloc[0]

    forest = result.loc[
        result["Model"] == "Random Forest"
    ].iloc[0]

    a, b, c = st.columns(3)

    a.metric(
        "Actual Closing Price",
        money(actual_price)
    )

    b.metric(
        "LSTM Predicted Price",
        money(lstm["Predicted Price"])
    )

    c.metric(
        "Random Forest Predicted Price",
        money(forest["Predicted Price"])
    )

    a, b = st.columns(2)

    a.metric(
        "LSTM Prediction Error",
        f"{lstm['Error (%)']:.2f}%"
    )

    b.metric(
        "Random Forest Prediction Error",
        f"{forest['Error (%)']:.2f}%"
    )

    st.success(
        f"{best['Model']} was closer to the actual "
        f"price for this session, with an error of "
        f"{money(best['Absolute Error'])}."
    )

    fig = go.Figure(
        go.Bar(
            x=[
                "Actual Price",
                "LSTM",
                "Random Forest"
            ],
            y=[
                actual_price,
                lstm["Predicted Price"],
                forest["Predicted Price"]
            ],
            marker_color=[
                "#36A58A",
                "#7952C7",
                "#4F83CC"
            ]
        )
    )

    fig.update_layout(
        title="Actual Price vs Predicted Prices",
        yaxis_title=data.get("currency", "")
    )

    display_chart(fig, 380)

    st.dataframe(
        result.round(2),
        hide_index=True,
        width="stretch"
    )

    st.caption(
        "The best model for one session may not "
        "be the best model over a longer period."
    )

    st.download_button(
        "Download Daily Comparison",
        result.to_csv(index=False),
        file_name=f"{symbol}_daily_comparison.csv",
        mime="text/csv"
    )


def show_simple_price_results(
    result, training, model, horizon
):

    prices = training["Close"].to_numpy()

    latest = float(prices[-1])

    forecasts = np.asarray(
        result["forecasts"]
    )

    expected = float(forecasts[-1])

    change = (
        (expected - latest) / latest
    ) * 100

    st.subheader("Your Prediction Results")

    a, b, c = st.columns(3)

    a.metric(
        "Latest Completed Price",
        money(latest)
    )

    b.metric(
        "Expected Future Price",
        money(expected)
    )

    c.metric(
        "Expected Change",
        f"{change:+.2f}%"
    )

    if change > 0:

        direction = "UPWARD"
        color = "#267451"
        background = "#E2F2E9"
        explanation = "increase"

    elif change < 0:

        direction = "DOWNWARD"
        color = "#A34C65"
        background = "#FCE7E5"
        explanation = "decrease"

    else:

        direction = "STABLE"
        color = "#98661D"
        background = "#FFF0D7"
        explanation = "remain unchanged"

    status_card(
        "EXPECTED PRICE MOVEMENT",
        direction,
        f"Prediction for {horizon} trading sessions",
        color,
        background
    )

    st.write(
        f"According to {model}, the price of {name} "
        f"may {explanation} from {money(latest)} "
        f"to {money(expected)} over the next "
        f"{horizon} trading sessions."
    )

    forecast_table = pd.DataFrame({
        "Trading Session": range(1, horizon + 1),
        "Predicted Price": forecasts,
        "Expected Change (%)":
            (forecasts - latest) / latest * 100
    })

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=list(range(horizon + 1)),
            y=[latest] + forecasts.tolist(),
            mode="lines+markers",
            name="Predicted Price",
            line=dict(
                color="#7952C7",
                width=3
            ),
            marker=dict(size=9)
        )
    )

    fig.add_hline(
        y=latest,
        line_dash="dash",
        line_color="#36A58A",
        annotation_text="Latest Completed Price"
    )

    fig.update_layout(
        title=f"{name} - Future Price Prediction",
        xaxis_title="Future Trading Session",
        yaxis_title=data.get("currency", "")
    )

    display_chart(fig, 420)

    st.subheader("Day-by-Day Predictions")

    st.dataframe(
        forecast_table.round(2),
        hide_index=True,
        width="stretch"
    )

    st.download_button(
        "Download Price Predictions",
        forecast_table.to_csv(index=False),
        file_name=f"{symbol}_{model}_forecast.csv",
        mime="text/csv"
    )

    with st.expander(
        "Model Performance and Technical Details"
    ):

        a, b = st.columns(2)

        a.metric(
            "Average Prediction Error (MAE)",
            money(result["mae"])
        )

        b.metric(
            "Average Percentage Error (MAPE)",
            f"{result['mape']:.2f}%"
        )

        a, b = st.columns(2)

        a.metric(
            "Root Mean Squared Error",
            money(result["rmse"])
        )

        b.metric(
            "Trend Prediction Accuracy",
            f"{result['accuracy']:.2f}%"
        )

        st.write(
            "Average prediction error tells us "
            "how far the predicted price was "
            "from the actual price on test data."
        )

        comparison = pd.DataFrame({
            "Date": training["Date"].iloc[
                result["test_start"]:
            ].to_numpy(),
            "Actual Price": result["actual"],
            "Predicted Price": result["predicted"],
            "Previous Price Baseline": result["naive"]
        })

        line_chart(
            comparison,
            [
                "Actual Price",
                "Predicted Price",
                "Previous Price Baseline"
            ],
            "Historical Model Performance",
            400
        )

        st.caption(
            "Previous-price baseline error: "
            + money(result["naive_mae"])
        )

        if result["mae"] < result["naive_mae"]:

            st.success(
                "The model performed better than "
                "the previous-price baseline."
            )

        else:

            st.warning(
                "The model did not outperform "
                "the previous-price baseline."
            )

        st.caption(
            "Evaluation uses a chronological 80/20 "
            "split and one-session test predictions."
        )

    st.caption(
        "Future predictions are estimates, not "
        "guaranteed prices. Multi-session predictions "
        "have not been separately validated."
    )


def show_simple_garch_results(
    result, training, horizon
):

    volatility = np.asarray(
        result["volatility"]
    )

    annualized = float(
        np.sqrt(
            np.mean(volatility ** 2) * 252
        )
    )

    if annualized < 15:

        risk = "LOW"
        color = "#267451"
        background = "#E2F2E9"

    elif annualized < 30:

        risk = "MODERATE"
        color = "#98661D"
        background = "#FFF0D7"

    else:

        risk = "HIGH"
        color = "#A34C65"
        background = "#FCE7E5"

    st.subheader("Future Market Risk")

    a, b, c = st.columns(3)

    a.metric(
        "Next Session Fluctuation",
        f"{volatility[0]:.2f}%"
    )

    b.metric(
        "Average Daily Volatility",
        f"{volatility.mean():.2f}%"
    )

    c.metric(
        "Expected Risk Level",
        risk
    )

    status_card(
        "MARKET RISK PREDICTION",
        risk,
        f"Estimated annualized volatility: "
        f"{annualized:.2f}%",
        color,
        background
    )

    st.write(
        f"GARCH estimates that {name} may experience "
        f"{risk.lower()} volatility over the next "
        f"{horizon} trading sessions."
    )

    st.info(
        "Volatility describes how strongly prices "
        "may fluctuate. It does not tell us whether "
        "the price will increase or decrease."
    )

    table = pd.DataFrame({
        "Trading Session": range(1, horizon + 1),
        "Expected Daily Volatility (%)": volatility
    })

    fig = go.Figure(
        go.Scatter(
            x=table["Trading Session"],
            y=volatility,
            mode="lines+markers",
            line=dict(
                color="#7952C7",
                width=3
            ),
            fill="tozeroy",
            fillcolor="rgba(121,82,199,0.12)"
        )
    )

    fig.update_layout(
        title="Expected Future Price Fluctuations",
        xaxis_title="Future Trading Session",
        yaxis_title="Daily Volatility (%)"
    )

    display_chart(fig, 420)

    st.dataframe(
        table.round(2),
        hide_index=True,
        width="stretch"
    )

    st.download_button(
        "Download Risk Prediction",
        table.to_csv(index=False),
        file_name=f"{symbol}_risk_forecast.csv",
        mime="text/csv"
    )

    with st.expander("GARCH Technical Details"):

        a, b, c = st.columns(3)

        a.metric(
            "Omega",
            f"{result['omega']:.4f}"
        )

        b.metric(
            "Alpha",
            f"{result['alpha']:.4f}"
        )

        c.metric(
            "Beta",
            f"{result['beta']:.4f}"
        )

        a, b = st.columns(2)

        a.metric(
            "AIC",
            f"{result['aic']:.2f}"
        )

        b.metric(
            "BIC",
            f"{result['bic']:.2f}"
        )

        st.write(
            "Omega represents the constant variance "
            "component. Alpha represents recent market "
            "shocks. Beta represents volatility persistence."
        )

        st.caption(
            "AIC and BIC measure model fit, not "
            "future prediction accuracy."
        )

    st.caption(
        "Risk levels use illustrative annualized "
        "volatility thresholds of 15% and 30%. "
        "They are not comprehensive financial risk ratings."
    )



def show_ai_predictions():

    st.subheader("AI Predictions")

    st.write(
        "Predict future prices and understand "
        "how much market prices may fluctuate."
    )

    try:
        with st.spinner("Loading historical data..."):
            training = load_training_data(symbol)

    except Exception as error:
        st.error(f"Unable to load data: {error}")
        return

    is_indian_stock = symbol.endswith(".NS")

    timezone = (
        "Asia/Kolkata"
        if is_indian_stock
        else "America/New_York"
    )

    now = pd.Timestamp.now(tz=timezone)

    today = (
        now.tz_localize(None).normalize()
    )

    include_today = (
        is_indian_stock
        and now.weekday() < 5
        and now.hour >= 16
    )

    if include_today:
        training = training[
            training["Date"] <= today
        ].reset_index(drop=True)
    else:
        training = training[
            training["Date"] < today
        ].reset_index(drop=True)

    if len(training) < 150:
        st.warning("Not enough historical data.")
        return

    prices = tuple(
        training["Close"].astype(float)
    )

    a, b, c = st.columns(3)

    a.metric("Selected Asset", name)

    b.metric(
        "Historical Records",
        len(training)
    )

    c.metric(
        "Latest Training Date",
        training["Date"].iloc[-1].strftime(
            "%d %b %Y"
        )
    )

    st.caption(
        "Uses up to five years of historical data. "
        "Indian stock data for today is included "
        "after 4 PM IST when available. "
        "Current-day commodity data is excluded "
        "to avoid incomplete trading records."
    )

    st.divider()

    prediction_tab, comparison_tab = st.tabs([
        "Generate Prediction",
        "Daily Price Comparison"
    ])

    with prediction_tab:

        a, b = st.columns(2)

        model = a.selectbox(
            "Select Prediction Model",
            ["LSTM", "Random Forest", "GARCH"],
            format_func=lambda x: {
                "LSTM": "LSTM - Price Prediction",
                "Random Forest":
                    "Random Forest - Price Prediction",
                "GARCH":
                    "GARCH - Volatility Prediction"
            }[x]
        )

        horizon = b.selectbox(
            "Prediction Period",
            [1, 7, 15, 30],
            index=1,
            format_func=lambda x:
                f"{x} trading days"
        )

        descriptions = {
            "LSTM":
                "Studies past price patterns "
                "to predict future prices.",

            "Random Forest":
                "Combines multiple decision trees "
                "to predict future prices.",

            "GARCH":
                "Predicts how much the market price "
                "may fluctuate in the future."
        }

        st.info(descriptions[model])

        forecast_key = (
            symbol,
            model,
            horizon,
            prices
        )

        button_text = (
            "Predict Price Fluctuations"
            if model == "GARCH"
            else "Predict Future Price"
        )

        if st.button(
            button_text,
            key="simple_predict_button",
            width="stretch"
        ):

            st.session_state.pop(
                "simple_forecast_result",
                None
            )

            try:

                with st.spinner(
                    f"Running {model}. Please wait..."
                ):

                    if model == "GARCH":

                        result = cached_garch_forecast(
                            prices,
                            horizon
                        )

                    else:

                        result = cached_price_forecast(
                            prices,
                            model,
                            horizon
                        )

                    st.session_state[
                        "simple_forecast_result"
                    ] = {
                        "key": forecast_key,
                        "result": result
                    }

            except Exception as error:

                st.error(
                    f"Prediction failed: {error}"
                )

        saved = st.session_state.get(
            "simple_forecast_result"
        )

        if saved and saved["key"] == forecast_key:

            if model == "GARCH":

                show_simple_garch_results(
                    saved["result"],
                    training,
                    horizon
                )

            else:

                show_simple_price_results(
                    saved["result"],
                    training,
                    model,
                    horizon
                )

    with comparison_tab:

        show_daily_results(training)




if page == "Dashboard":

    show_dashboard()

elif page == "Market Analysis":

    show_market_analysis()

elif page == "AI Predictions":

    show_ai_predictions()

elif page == "History":

    show_history()

elif page == "AI Chatbot":
    from chatbot import show_chatbot
    show_chatbot(API_BASE, symbol, name)



# ==================================================
# FOOTER
# ==================================================

st.divider()

st.markdown(
    '<div style="background:#FFFFFF;'
    'border:1px solid #E5DFF5;'
    'border-radius:18px;'
    'text-align:center;'
    'padding:24px;'
    'color:#807392;">'

    '<div style="color:#7952C7;'
    'font-size:18px;'
    'font-weight:800;">'

    'MarketPulse AI'

    '</div>'

    '<div style="font-size:13px;'
    'margin-top:6px;">'

    'Stock Market Trend & Volatility Forecaster'

    '</div>'

    '<div style="font-size:11px;'
    'margin-top:10px;">'

    'Educational market research platform. '
    'Market prices may be delayed or adjusted. '
    'Signals and forecasts are experimental '
    'and not investment recommendations.'

    '</div>'

    '</div>',
    unsafe_allow_html=True
)
