
import os
import requests
import pandas as pd
import streamlit as st
import plotly.graph_objects as go


API_BASE = os.getenv(
    "API_BASE",
    "http://127.0.0.1:8000"
).rstrip("/")


@st.cache_data(ttl=300, show_spinner=False)
def market_api(endpoint, symbol=None):

    params = {"symbol": symbol} if symbol else {}

    response = requests.get(
        API_BASE + endpoint,
        params=params,
        timeout=45
    )

    response.raise_for_status()

    return response.json()


def format_price(value, currency):

    prefix = {
        "INR": "₹",
        "USD": "$",
        "POINTS": ""
    }.get(currency, "")

    return f"{prefix}{value:,.2f}"


def signal_style(value):

    colors = {
        "BUY": "#15803D",
        "SELL": "#DC2626",
        "HOLD": "#B45309"
    }

    return (
        f"background-color: "
        f"{colors.get(value, '#64748B')};"
        "color:white;font-weight:bold;"
    )


def show_live_dashboard():

    st.markdown("""
    <style>
    [data-testid="stMetric"] {
        background: #17263D;
        border: 1px solid #344C70;
        padding: 18px;
        border-radius: 14px;
    }

    [data-testid="stMetricLabel"] *,
    [data-testid="stMetricValue"] * {
        color: #FFFFFF !important;
    }

    .market-header {
        background: linear-gradient(
            120deg, #142D50, #343064
        );
        padding: 28px;
        border-radius: 18px;
        color: white;
        margin-bottom: 20px;
    }
    </style>

    <div class="market-header">
        <h1 style="color:white;">
            MarketPulse AI
        </h1>
        <p style="color:#DCE7FA;">
            Intelligent Stock & Commodity
            Market Analysis
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.caption(
        "Latest available daily market data "
        "from Yahoo Finance."
    )

    if st.button(
        "Refresh Market Data",
        key="market_refresh"
    ):

        market_api.clear()

        st.session_state.pop(
            "market_table", None
        )

        st.session_state.pop(
            "market_failed", None
        )

        st.rerun()

    try:

        assets = market_api(
            "/market/assets"
        )["assets"]

    except Exception as error:

        st.error(
            "Market backend is unavailable."
        )

        st.write(str(error))
        return

    # =====================================
    # MARKET SELECTION
    # =====================================

    left, right = st.columns(2)

    category = left.selectbox(
        "Market Category",
        [
            "All Assets",
            "Stocks",
            "Commodities",
            "Market Indices"
        ],
        key="market_category"
    )

    if category == "Stocks":

        filtered = {
            name: symbol
            for name, symbol in assets.items()
            if symbol.endswith(".NS")
        }

    elif category == "Commodities":

        filtered = {
            name: symbol
            for name, symbol in assets.items()
            if symbol.endswith("=F")
        }

    elif category == "Market Indices":

        filtered = {
            name: symbol
            for name, symbol in assets.items()
            if symbol.startswith("^")
        }

    else:

        filtered = assets

    if not filtered:
        st.warning("No supported assets.")
        return

    selected = right.selectbox(
        "Search Stock or Commodity",
        list(filtered.keys()),
        key="market_selected"
    )

    symbol = filtered[selected]

    try:

        with st.spinner(
            f"Analysing {selected}..."
        ):

            data = market_api(
                "/market/analysis",
                symbol
            )

            history = market_api(
                "/market/history",
                symbol
            )

    except Exception as error:

        st.error(
            "Unable to retrieve market data."
        )

        st.write(str(error))
        return

    currency = data["currency"]

    def price(value):

        return format_price(
            value, currency
        )

    st.subheader(selected)

    st.caption(
        f'{symbol} | {data["unit"]} | '
        f'Data date: {data["data_date"]}'
    )

    # =====================================
    # MARKET PRICE CARDS
    # =====================================

    a, b, c, d = st.columns(4)

    a.metric(
        "Latest Price",
        price(data["price"]),
        f'{data["change_percent"]:+.2f}%'
    )

    b.metric(
        "Previous Close",
        price(data["previous_close"])
    )

    c.metric(
        "Day High",
        price(data["day_high"])
    )

    d.metric(
        "Day Low",
        price(data["day_low"])
    )

    a, b, c, d = st.columns(4)

    a.metric(
        "52-Week High",
        price(data["year_high"])
    )

    b.metric(
        "52-Week Low",
        price(data["year_low"])
    )

    c.metric(
        "Market Trend",
        data["trend"]
    )

    d.metric(
        "Risk Level",
        data["risk"]
    )

    # =====================================
    # PRICE POSITION
    # =====================================

    st.subheader("Price Level Analysis")

    low = data["year_low"]
    high = data["year_high"]

    if high > low:

        position = (
            (data["price"] - low)
            / (high - low)
        )

        position = max(
            0.0, min(1.0, position)
        )

        if position >= 0.75:
            level = "NEAR YEARLY HIGH"

        elif position <= 0.25:
            level = "NEAR YEARLY LOW"

        else:
            level = "MID-RANGE"

        st.progress(
            float(position)
        )

        st.write(
            f"Price position: {level}"
        )

        st.caption(
            f"{position * 100:.2f}% "
            "of the 52-week price range. "
            "This is not a valuation measure."
        )

    # =====================================
    # MARKET DECISION SIGNAL
    # =====================================

    st.subheader("Market Decision Signal")

    signal = data["signal"]

    colors = {
        "BUY": "#15803D",
        "SELL": "#DC2626",
        "HOLD": "#B45309",
        "N/A": "#64748B"
    }

    color = colors.get(
        signal, "#64748B"
    )

    a, b = st.columns([1, 2])

    with a:

        st.markdown(
            f"""
            <div style="
                background:{color};
                padding:28px;
                border-radius:16px;
                color:white;
                text-align:center;
            ">
                EXPERIMENTAL SIGNAL
                <div style="
                    font-size:42px;
                    font-weight:bold;
                ">
                    {signal}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.caption(
            f'Indicator score: '
            f'{data["signal_score"]}'
        )

    with b:

        st.markdown(
            "#### Reasons behind the signal"
        )

        for reason in data["reasons"]:
            st.write("•", reason)

    # =====================================
    # HISTORICAL PRICE CHART
    # =====================================

    st.subheader("Interactive Market Chart")

    df = pd.DataFrame(history["data"])

    if df.empty:
        st.warning("No historical data.")
        return

    df["Date"] = pd.to_datetime(
        df["Date"],
        utc=True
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
        key="market_period"
    )

    days = {
        "1 Month": 30,
        "3 Months": 90,
        "6 Months": 180,
        "1 Year": 365
    }[period]

    chart_df = df[
        df["Date"] >= (
            df["Date"].max()
            - pd.Timedelta(days=days)
        )
    ]

    fig = go.Figure()

    fig.add_trace(
        go.Candlestick(
            x=chart_df["Date"],
            open=chart_df["Open"],
            high=chart_df["High"],
            low=chart_df["Low"],
            close=chart_df["Close"],
            name="Market Price",
            increasing_line_color="#34D399",
            decreasing_line_color="#FB7185"
        )
    )

    for column, label, color in [
        ("SMA_20", "SMA 20", "#FBBF24"),
        ("SMA_50", "SMA 50", "#60A5FA")
    ]:

        fig.add_trace(
            go.Scatter(
                x=chart_df["Date"],
                y=chart_df[column],
                name=label,
                line=dict(color=color)
            )
        )

    fig.update_layout(
        template="plotly_dark",
        height=480,
        paper_bgcolor="#17263D",
        plot_bgcolor="#17263D",
        xaxis_rangeslider_visible=False,
        yaxis_title=currency,
        legend=dict(orientation="h")
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )

    # =====================================
    # TECHNICAL INDICATORS
    # =====================================

    st.subheader("Technical Indicators")

    a, b, c = st.columns(3)

    a.metric(
        "RSI",
        data["rsi"]
    )

    b.metric(
        "MACD",
        data["macd"]
    )

    c.metric(
        "Annualized Historical Volatility",
        f'{data["volatility"]}%'
    )

    rsi_fig = go.Figure()

    rsi_fig.add_trace(
        go.Scatter(
            x=chart_df["Date"],
            y=chart_df["RSI"],
            name="RSI",
            line=dict(
                color="#C4B5FD",
                width=3
            )
        )
    )

    rsi_fig.add_hline(
        y=70,
        line_dash="dash",
        line_color="#FB7185"
    )

    rsi_fig.add_hline(
        y=30,
        line_dash="dash",
        line_color="#34D399"
    )

    rsi_fig.update_layout(
        title="Relative Strength Index",
        template="plotly_dark",
        paper_bgcolor="#17263D",
        plot_bgcolor="#17263D",
        height=320,
        yaxis_range=[0, 100]
    )

    st.plotly_chart(
        rsi_fig,
        width="stretch"
    )

    # =====================================
    # COMPLETE MARKET OVERVIEW
    # =====================================

    st.subheader("Stock & Commodity Overview")

    if st.button(
        "Load All Market Prices",
        key="load_all_markets"
    ):

        rows = []
        failed = []

        progress = st.progress(0)

        for i, (name, ticker) in enumerate(
            assets.items()
        ):

            try:

                item = market_api(
                    "/market/analysis",
                    ticker
                )

                rows.append({
                    "Asset": name,
                    "Price": item["price"],
                    "Currency": item["currency"],
                    "Change (%)":
                        item["change_percent"],
                    "Trend": item["trend"],
                    "Risk": item["risk"],
                    "Signal": item["signal"],
                    "Data Date": item["data_date"]
                })

            except Exception:

                failed.append(name)

            progress.progress(
                (i + 1) / len(assets)
            )

        st.session_state[
            "market_table"
        ] = rows

        st.session_state[
            "market_failed"
        ] = failed

    if st.session_state.get("market_table"):

        table = pd.DataFrame(
            st.session_state["market_table"]
        )

        # Market signal counts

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

        # Top gainers and losers

        a, b = st.columns(2)

        with a:

            st.markdown("#### Top Gainers")

            gainers = table[
                table["Change (%)"] > 0
            ].nlargest(5, "Change (%)")

            st.dataframe(
                gainers[
                    ["Asset", "Change (%)"]
                ],
                hide_index=True,
                width="stretch"
            )

        with b:

            st.markdown("#### Top Losers")

            losers = table[
                table["Change (%)"] < 0
            ].nsmallest(5, "Change (%)")

            st.dataframe(
                losers[
                    ["Asset", "Change (%)"]
                ],
                hide_index=True,
                width="stretch"
            )

        # Search and signal filtering

        search = st.text_input(
            "Search Market Assets",
            key="market_table_search"
        )

        signal_filter = st.selectbox(
            "Filter by Signal",
            [
                "All",
                "BUY",
                "SELL",
                "HOLD",
                "N/A"
            ],
            key="market_signal_filter"
        )

        display = table.copy()

        if search:

            display = display[
                display["Asset"].str.contains(
                    search,
                    case=False,
                    regex=False
                )
            ]

        if signal_filter != "All":

            display = display[
                display["Signal"]
                == signal_filter
            ]

        styled = display.style.map(
            signal_style,
            subset=["Signal"]
        ).format({
            "Price": "{:,.2f}",
            "Change (%)": "{:+.2f}%"
        })

        st.dataframe(
            styled,
            width="stretch",
            hide_index=True
        )

        st.download_button(
            "Download Market Report",
            table.to_csv(index=False),
            file_name="market_report.csv",
            mime="text/csv"
        )

    if st.session_state.get("market_failed"):

        st.warning(
            "Unavailable assets: "
            + ", ".join(
                st.session_state["market_failed"]
            )
        )

    st.divider()

    st.info(
        "Educational market analysis. "
        "Prices may be delayed or adjusted. "
        "Signals are experimental technical "
        "indicator outputs, not validated "
        "investment recommendations."
    )
