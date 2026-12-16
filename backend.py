
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from contextlib import closing

from database import get_connection, DB_PATH


# ============================================================
# 1. FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="MarketPulse API",
    description="Stock Market Intelligent Forecaster Backend",
    version="1.0.0"
)


# ============================================================
# 2. CORS CONFIGURATION
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8501",
        "http://127.0.0.1:8501"
    ],
    allow_credentials=False,
    allow_methods=["GET"],
    allow_headers=["*"]
)


# ============================================================
# 3. DATABASE HELPER
# ============================================================

def fetch_data(query, parameters=()):

    try:

        with closing(get_connection()) as connection:

            rows = connection.execute(
                query,
                parameters
            ).fetchall()

            return [dict(row) for row in rows]

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


# ============================================================
# 4. HOME ENDPOINT
# ============================================================

@app.get("/")
def home():

    return {
        "application": "MarketPulse",
        "message": "MarketPulse backend is running",
        "version": "1.0.0"
    }


# ============================================================
# 5. HEALTH CHECK
# ============================================================

@app.get("/health")
def health():

    if not DB_PATH.exists():

        raise HTTPException(
            status_code=503,
            detail="Database not found"
        )

    tables = fetch_data(
        "SELECT name FROM sqlite_master "
        "WHERE type='table' ORDER BY name"
    )

    available = [row["name"] for row in tables]

    required = {
        "stock_data",
        "predictions",
        "model_metrics",
        "garch_forecasts"
    }

    if not required.issubset(available):

        raise HTTPException(
            status_code=503,
            detail="Required database tables are missing"
        )

    return {
        "status": "healthy",
        "backend": "connected",
        "database": "connected",
        "tables": available
    }


# ============================================================
# 6. HISTORICAL STOCK DATA
# ============================================================

@app.get("/stocks")
def get_stocks(
    limit: int = Query(
        default=10000,
        ge=1,
        le=10000
    )
):

    data = fetch_data(
        "SELECT * FROM stock_data "
        "ORDER BY Date DESC LIMIT ?",
        (limit,)
    )

    data.reverse()

    return {
        "stock": "ADANIPORTS",
        "total_records": len(data),
        "data": data
    }


# ============================================================
# 7. STOCK SUMMARY
# ============================================================

@app.get("/summary")
def get_summary():

    result = fetch_data(
        "SELECT COUNT(*) AS total_records, "
        "MIN(Price) AS lowest_price, "
        "MAX(Price) AS highest_price, "
        "AVG(Price) AS average_price, "
        "MIN(Date) AS first_date, "
        "MAX(Date) AS last_date "
        "FROM stock_data"
    )

    latest = fetch_data(
        "SELECT * FROM stock_data "
        "ORDER BY Date DESC LIMIT 1"
    )

    if not latest:

        raise HTTPException(
            status_code=404,
            detail="Stock data not available"
        )

    summary = result[0]

    return {
        "stock": "ADANIPORTS",
        "total_records": summary["total_records"],
        "lowest_price": summary["lowest_price"],
        "highest_price": summary["highest_price"],
        "average_price": summary["average_price"],
        "first_date": summary["first_date"],
        "last_date": summary["last_date"],
        "latest_price": latest[0]["Price"],
        "trend": latest[0].get("Trend"),
        "risk": latest[0].get("Risk_Regime")
    }


# ============================================================
# 8. MODEL PREDICTIONS
# ============================================================

@app.get("/predictions")
def get_predictions(
    limit: int = Query(
        default=10000,
        ge=1,
        le=10000
    )
):

    data = fetch_data(
        "SELECT * FROM predictions "
        "ORDER BY Date DESC LIMIT ?",
        (limit,)
    )

    data.reverse()

    return {
        "total_records": len(data),
        "data": data
    }


# ============================================================
# 9. MODEL PERFORMANCE METRICS
# ============================================================

@app.get("/metrics")
def get_metrics():

    data = fetch_data(
        "SELECT * FROM model_metrics"
    )

    return {
        "total_models": len(data),
        "data": data
    }


# ============================================================
# 10. GARCH VOLATILITY FORECAST
# ============================================================

@app.get("/volatility")
def get_volatility():

    data = fetch_data(
        "SELECT * FROM garch_forecasts "
        "ORDER BY Date ASC"
    )

    return {
        "model": "GARCH",
        "total_records": len(data),
        "data": data
    }
# ============================================================
# LIVE MARKET ANALYSIS API
# ============================================================

from market_data import (
    ASSETS,
    analyze_asset,
    fetch_market_data,
    calculate_indicators
)


@app.get("/market/assets")
def get_market_assets():

    return {
        "total": len(ASSETS),
        "assets": ASSETS
    }


@app.get("/market/analysis")
def get_market_analysis(symbol: str):

    if symbol not in ASSETS.values():
        raise HTTPException(
            status_code=400,
            detail="Unsupported market symbol"
        )

    try:
        return analyze_asset(symbol)

    except Exception as error:
        raise HTTPException(
            status_code=503,
            detail=str(error)
        )


@app.get("/market/history")
def get_market_history(symbol: str, period: str = Query(default="1y", pattern="^(1y|5y)$")):

    if symbol not in ASSETS.values():
        raise HTTPException(
            status_code=400,
            detail="Unsupported market symbol"
        )

    try:

        df = fetch_market_data(symbol, period=period)
        df = calculate_indicators(df)

        df = df.reset_index()
        df["Date"] = df["Date"].astype(str)

        columns = [
            "Date", "Open", "High", "Low",
            "Close", "Volume", "SMA_20",
            "SMA_50", "RSI", "MACD",
            "MACD_SIGNAL", "Volatility"
        ]

        df = df[columns]

        return {
            "symbol": symbol,
            "data": df.astype(object).where(
                df.notna(), None
            ).to_dict(orient="records")
        }

    except Exception as error:

        raise HTTPException(
            status_code=503,
            detail=str(error)
        )