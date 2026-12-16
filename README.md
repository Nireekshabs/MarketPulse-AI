# MarketPulse - Stock Market Intelligent Forecaster

## Review 2 - Full-Stack Implementation

## 1. Project Overview

MarketPulse is a full-stack stock market intelligence
and historical forecasting application that uses machine
learning, deep learning and statistical techniques to
analyse stock prices, market trends and volatility.

The application integrates a Streamlit frontend,
FastAPI backend and SQLite database to provide an
interactive stock market analytics platform.

## 2. Project Objectives

- Analyse historical stock market data.
- Identify market trends and risk levels.
- Evaluate stock price prediction models.
- Analyse market volatility using GARCH.
- Compare machine learning model performance.
- Provide an interactive and user-friendly dashboard.
- Integrate frontend, backend and database using REST APIs.

## 3. Technology Stack

| Component | Technology |
|---|---|
| Frontend | Streamlit |
| Backend | FastAPI |
| Database | SQLite |
| Programming Language | Python |
| API Communication | REST API and JSON |
| Data Processing | Pandas and NumPy |
| Visualization | Plotly and Matplotlib |
| Machine Learning | Scikit-learn |
| Deep Learning | TensorFlow and Keras |
| Statistical Modelling | ARCH and GARCH |
| Backend Server | Uvicorn |

## 4. System Architecture

Historical Stock Dataset
        |
        v
Data Preprocessing
        |
        v
Machine Learning and Statistical Models
        |
        v
SQLite Database
        |
        v
FastAPI REST API
        |
        v
Streamlit Frontend
        |
        v
Interactive User Dashboard

## 5. Dataset Information

- Dataset: ADANIPORTS.csv
- Company: Adani Ports
- Exchange: NSE
- Starting Date: 1 June 2011
- Ending Date: 30 April 2021
- Total Historical Records: 2456

The unscaled Last column is used as a price proxy.

## 6. Algorithms Implemented

### LSTM
A deep learning model used to learn sequential
patterns in historical stock prices.

### Linear Regression
A baseline regression model used to estimate
stock prices and compare prediction performance.

### Random Forest
A machine learning classification algorithm used
to predict market movement direction.

### Naive Model
A baseline forecasting method that uses the
previous observed price as the prediction.

### GARCH
A statistical model used to estimate and
forecast market volatility.

## 7. Database Structure

Database Name: marketpulse.db

| Table | Records |
|---|---:|
| stock_data | 2456 |
| predictions | 492 |
| garch_forecasts | 99 |
| model_metrics | 5 |
| Total | 3052 |

## 8. REST API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | / | Backend information |
| GET | /health | System and database status |
| GET | /stocks | Historical stock records |
| GET | /summary | Stock market summary |
| GET | /predictions | Model predictions |
| GET | /metrics | Model evaluation results |
| GET | /volatility | GARCH volatility forecasts |

## 9. Application Features

### Dashboard

- Historical stock price overview
- Market growth percentage
- Highest and lowest stock prices
- Interactive price visualization
- Time-period selection

### Market Analytics

- Market trend analysis
- Price growth and decline analysis
- Volatility visualization
- Risk classification

### AI Predictions

- Actual versus predicted stock prices
- LSTM prediction visualization
- Naive model prediction visualization
- Linear Regression prediction visualization
- Model performance comparison
- Prediction error analysis
- GARCH volatility forecasts

### Historical Data

- Historical stock records
- Time-period filtering
- CSV download functionality

### System Connectivity

- FastAPI connection status
- SQLite database connection status
- Data refresh functionality
- REST API integration

## 10. Project Structure

Stock_Market_Intelligent_Forecaster_Review2/
    app.py
    app_backup.py
    backend.py
    database.py
    marketpulse.db
    inspect_dataset.py
    preprocess.py
    train_models.py
    requirements.txt
    RUN_PROJECT.ps1
    README.md
    data/
        raw/
        processed/
    models/
    outputs/

## 11. Installation and Setup

Python 3.11 is recommended.

From the parent folder, create a virtual environment
if one does not already exist:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
cd Stock_Market_Intelligent_Forecaster_Review2
python -m pip install -r requirements.txt
```

For initial dataset processing and model generation:

```powershell
python inspect_dataset.py
python preprocess.py
python train_models.py
python database.py
```

These commands are not required for every startup
when the generated outputs and database already exist.

## 12. Running the Application

From inside the project folder, execute:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\RUN_PROJECT.ps1
```

The startup script launches FastAPI, checks database
connectivity and starts the Streamlit frontend.

Frontend URL:

http://localhost:8501

Backend API Documentation:

http://127.0.0.1:8000/docs

Backend Health Check:

http://127.0.0.1:8000/health

## 13. Model Evaluation

The models are evaluated using an 80/20
chronological training and testing split.

Evaluation metrics include:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- Direction Accuracy

Model performance is compared against baseline
forecasting methods. Advanced models do not
necessarily outperform simpler baseline models.

## 14. Review 2 Enhancements

- Full-stack application architecture
- Dedicated FastAPI backend
- SQLite database integration
- REST API communication
- Improved interactive frontend
- Simplified stock market visualizations
- Model performance comparison
- Historical data download
- System connectivity indicators
- Single-command application startup

## 15. Testing

- Backend API connectivity
- Database connectivity
- Frontend and backend communication
- Historical stock data retrieval
- Model prediction retrieval
- Model metrics retrieval
- Volatility forecast retrieval
- CSV download functionality
- Automatic application startup

## 16. Limitations

The supplied dataset contains transformed or normalized
Open, High, Low, Close, Volume and Log_Return values.

The unscaled Last column is used as a price proxy,
and log returns are recomputed from it.

The historical series changes its symbol from
MUNDRAPORT to ADANIPORTS.

The application performs historical backtesting
and is not connected to live stock market data.

GARCH volatility forecasts are generated using
expanding historical fits.

The project is intended for educational and research
purposes and does not provide investment advice.

## 17. Future Enhancements

- Live stock market data integration
- Multiple stock selection
- Future stock price forecasting
- User authentication
- Personalized stock watchlist
- Downloadable analytical reports
- Cloud deployment

## 18. Conclusion

MarketPulse demonstrates the integration of machine
learning, deep learning, statistical forecasting,
database management and full-stack web development
into a unified stock market intelligence platform.