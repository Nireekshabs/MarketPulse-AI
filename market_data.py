import yfinance as yf
import pandas as pd
import numpy as np


# ==========================================
# SUPPORTED STOCKS AND COMMODITIES
# ==========================================

ASSETS = {
    "HDFC Bank": "HDFCBANK.NS",
    "State Bank of India": "SBIN.NS",
    "Reliance Industries": "RELIANCE.NS",
    "TCS": "TCS.NS",
    "Infosys": "INFY.NS",
    "Adani Ports": "ADANIPORTS.NS",
    "Tata Steel": "TATASTEEL.NS",
    "Sun Pharma": "SUNPHARMA.NS",
    "Maruti Suzuki": "MARUTI.NS",
    "Bharti Airtel": "BHARTIARTL.NS",
    "Gold Futures": "GC=F",
    "Silver Futures": "SI=F",
    "Crude Oil Futures": "CL=F"
}


# ==========================================
# FETCH MARKET DATA
# ==========================================

def fetch_market_data(symbol, period="1y"):

    ticker = yf.Ticker(symbol)

    df = ticker.history(
        period=period,
        interval="1d",
        auto_adjust=True,
        timeout=20
    )

    if df.empty:
        raise ValueError(
            f"No data available for {symbol}"
        )

    df = df.dropna(subset=["Close"])
    df = df.sort_index()

    if len(df) < 50:
        raise ValueError(
            f"Insufficient historical data for {symbol}"
        )

    return df


# ==========================================
# TECHNICAL INDICATORS
# ==========================================

def calculate_indicators(df):

    df = df.copy()

    close = df["Close"]

    # Moving averages
    df["SMA_20"] = close.rolling(20).mean()
    df["SMA_50"] = close.rolling(50).mean()

    df["EMA_12"] = close.ewm(
        span=12,
        adjust=False
    ).mean()

    df["EMA_26"] = close.ewm(
        span=26,
        adjust=False
    ).mean()

    # MACD
    df["MACD"] = df["EMA_12"] - df["EMA_26"]

    df["MACD_SIGNAL"] = df["MACD"].ewm(
        span=9,
        adjust=False
    ).mean()

    # RSI
    delta = close.diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1/14,
        min_periods=14,
        adjust=False
    ).mean()

    avg_loss = loss.ewm(
        alpha=1/14,
        min_periods=14,
        adjust=False
    ).mean()

    rs = avg_gain / avg_loss

    df["RSI"] = 100 - (100 / (1 + rs))

    df.loc[
        (avg_loss == 0) & (avg_gain == 0),
        "RSI"
    ] = 50

    # Daily returns
    df["Returns"] = close.pct_change()

    # Annualized historical volatility
    df["Volatility"] = (
        df["Returns"].rolling(20).std()
        * np.sqrt(252)
        * 100
    )

    return df


# ==========================================
# PRELIMINARY SIGNAL ENGINE
# ==========================================

def generate_signal(latest):

    score = 0
    reasons = []

    required = [
        "Close", "SMA_20", "SMA_50",
        "RSI", "MACD", "MACD_SIGNAL"
    ]

    if not all(
        np.isfinite(float(latest[key]))
        for key in required
    ):
        return (
            "UNAVAILABLE",
            0,
            ["Insufficient indicator data"]
        )

    price = float(latest["Close"])
    sma20 = float(latest["SMA_20"])
    sma50 = float(latest["SMA_50"])
    rsi = float(latest["RSI"])
    macd = float(latest["MACD"])
    macd_signal = float(latest["MACD_SIGNAL"])

    if price > sma20:
        score += 1
        reasons.append(
            "Price above 20-day moving average"
        )
    elif price < sma20:
        score -= 1
        reasons.append(
            "Price below 20-day moving average"
        )

    if sma20 > sma50:
        score += 1
        reasons.append("Positive medium-term trend")
    elif sma20 < sma50:
        score -= 1
        reasons.append("Negative medium-term trend")

    if macd > macd_signal:
        score += 1
        reasons.append("Bullish MACD momentum")
    elif macd < macd_signal:
        score -= 1
        reasons.append("Bearish MACD momentum")

    if rsi > 70:
        score -= 1
        reasons.append("RSI indicates overbought conditions")

    elif rsi < 30:
        score += 1
        reasons.append("RSI indicates oversold conditions")

    if score >= 3:
        signal = "BUY"

    elif score <= -3:
        signal = "SELL"

    else:
        signal = "HOLD"

    return signal, score, reasons


# ==========================================
# HISTORICAL VOLATILITY CLASSIFICATION
# ==========================================

def calculate_risk(volatility):

    if not np.isfinite(volatility):
        return "UNAVAILABLE"

    if volatility < 15:
        return "LOW"

    elif volatility < 30:
        return "MODERATE"

    elif volatility < 50:
        return "HIGH"

    return "VERY HIGH"


# ==========================================
# COMPLETE MARKET ANALYSIS
# ==========================================

def analyze_asset(symbol):

    df = fetch_market_data(symbol)
    df = calculate_indicators(df)

    latest = df.iloc[-1]
    previous = df.iloc[-2]

    price = float(latest["Close"])
    previous_close = float(previous["Close"])

    change = price - previous_close

    change_percent = (
        change / previous_close
    ) * 100

    volatility = float(latest["Volatility"])

    signal, score, reasons = generate_signal(
        latest
    )

    if change > 0:
        movement = "UP"

    elif change < 0:
        movement = "DOWN"

    else:
        movement = "UNCHANGED"

    if latest["SMA_20"] > latest["SMA_50"]:
        trend = "BULLISH"

    elif latest["SMA_20"] < latest["SMA_50"]:
        trend = "BEARISH"

    else:
        trend = "NEUTRAL"

    if symbol in ["GC=F", "SI=F"]:
        currency = "USD"
        unit = "per troy ounce"

    elif symbol == "CL=F":
        currency = "USD"
        unit = "per barrel"

    elif symbol.startswith("^"):
        currency = "POINTS"
        unit = "index points"

        signal = "N/A"
        reasons.append(
            "Index is not directly tradable"
        )

    else:
        currency = "INR"
        unit = "per share"

    return {
        "symbol": symbol,
        "price": round(price, 2),
        "currency": currency,
        "unit": unit,
        "previous_close": round(previous_close, 2),
        "change": round(change, 2),
        "change_percent": round(change_percent, 2),
        "day_high": round(float(latest["High"]), 2),
        "day_low": round(float(latest["Low"]), 2),
        "year_high": round(float(df["High"].max()), 2),
        "year_low": round(float(df["Low"].min()), 2),
        "rsi": round(float(latest["RSI"]), 2),
        "macd": round(float(latest["MACD"]), 2),
        "volatility": round(volatility, 2),
        "risk": calculate_risk(volatility),
        "movement": movement,
        "trend": trend,
        "signal": signal,
        "signal_score": score,
        "reasons": reasons,
        "data_date": str(df.index[-1]),
        "source": "Yahoo Finance",
        "signal_type": "Rule-based experimental"
    }


# ==========================================
# TEST THE MODULE
# ==========================================

if __name__ == "__main__":

    print("\nMARKETPULSE AI - MARKET ANALYSIS")
    print("=" * 90)

    results = []

    for name, symbol in ASSETS.items():

        try:

            data = analyze_asset(symbol)

            results.append({
                "Asset": name,
                "Price": data["price"],
                "Currency": data["currency"],
                "Change %": data["change_percent"],
                "Trend": data["trend"],
                "RSI": data["rsi"],
                "Risk": data["risk"],
                "Signal": data["signal"]
            })

        except Exception as error:

            print(f"Error fetching {name}: {error}")

    if results:

        result_df = pd.DataFrame(results)

        print(result_df.to_string(index=False))

    else:

        print("No market data available.")

    print("=" * 90)