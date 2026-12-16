
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error
from arch import arch_model


LOOKBACK = 30


def validate_prices(prices):

    prices = np.asarray(prices, dtype=float).reshape(-1)

    if len(prices) < 120:
        raise ValueError("Not enough historical data.")

    if not np.all(np.isfinite(prices)):
        raise ValueError("Historical data contains invalid prices.")

    if np.any(prices <= 0):
        raise ValueError("This model requires positive historical prices.")

    return prices


def create_sequences(prices):

    X = []
    y = []

    for i in range(LOOKBACK, len(prices)):

        X.append(prices[i - LOOKBACK:i])
        y.append(prices[i])

    return np.asarray(X), np.asarray(y)


class PriceModel:

    def __init__(self, model_name):

        self.model_name = model_name
        self.scaler = None
        self.model = None

    def fit(self, prices):

        prices = validate_prices(prices)

        if self.model_name == "LSTM":

            import tensorflow as tf

            tf.keras.backend.clear_session()
            tf.keras.utils.set_random_seed(42)

            self.scaler = MinMaxScaler()

            scaled = self.scaler.fit_transform(
                prices.reshape(-1, 1)
            ).flatten()

            X, y = create_sequences(scaled)

            X = X.reshape(-1, LOOKBACK, 1)

            self.model = tf.keras.Sequential([
                tf.keras.layers.Input(shape=(LOOKBACK, 1)),
                tf.keras.layers.LSTM(
                    48,
                    return_sequences=True
                ),
                tf.keras.layers.Dropout(0.1),
                tf.keras.layers.LSTM(24),
                tf.keras.layers.Dense(16, activation="relu"),
                tf.keras.layers.Dense(1)
            ])

            self.model.compile(
                optimizer="adam",
                loss="mean_squared_error"
            )

            self.model.fit(
                X,
                y,
                epochs=20,
                batch_size=32,
                shuffle=False,
                verbose=0
            )

        elif self.model_name == "Random Forest":

            X, y = create_sequences(prices)

            self.model = RandomForestRegressor(
                n_estimators=150,
                max_depth=10,
                random_state=42,
                n_jobs=-1
            )

            self.model.fit(X, y)

        else:

            raise ValueError("Unsupported prediction model.")

        return self

    def predict(self, windows):

        windows = np.asarray(
            windows,
            dtype=float
        ).reshape(-1, LOOKBACK)

        if self.model_name == "LSTM":

            scaled = self.scaler.transform(
                windows.reshape(-1, 1)
            ).reshape(-1, LOOKBACK, 1)

            predicted = self.model.predict(
                scaled,
                verbose=0
            )

            predicted = self.scaler.inverse_transform(
                predicted.reshape(-1, 1)
            ).flatten()

        else:

            predicted = self.model.predict(windows)

        predicted = np.asarray(
            predicted,
            dtype=float
        ).flatten()

        if not np.all(np.isfinite(predicted)):
            raise ValueError("Invalid model prediction.")

        if np.any(predicted <= 0):
            raise ValueError("Model generated a non-positive price.")

        return predicted


def train_forecast(prices, model_name, horizon):

    prices = validate_prices(prices)

    split = int(len(prices) * 0.8)

    training = prices[:split]

    model = PriceModel(model_name).fit(training)

    X_test = np.asarray([
        prices[i - LOOKBACK:i]
        for i in range(split, len(prices))
    ])

    actual = prices[split:]

    predicted = model.predict(X_test)

    naive = X_test[:, -1]

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        np.mean((actual - predicted) ** 2)
    )

    mape = np.mean(
        np.abs((actual - predicted) / actual)
    ) * 100

    accuracy = np.mean(
        np.sign(predicted - naive)
        == np.sign(actual - naive)
    ) * 100

    naive_mae = mean_absolute_error(
        actual,
        naive
    )

    # Retrain using all available historical data.

    model = PriceModel(model_name).fit(prices)

    window = list(prices[-LOOKBACK:])

    forecasts = []

    for _ in range(horizon):

        prediction = float(
            model.predict(window[-LOOKBACK:])[0]
        )

        forecasts.append(prediction)
        window.append(prediction)

    return {
        "mae": float(mae),
        "rmse": float(rmse),
        "mape": float(mape),
        "accuracy": float(accuracy),
        "naive_mae": float(naive_mae),
        "actual": actual,
        "predicted": predicted,
        "naive": naive,
        "test_start": split,
        "forecasts": forecasts
    }


def daily_prediction_comparison(prices):

    prices = validate_prices(prices)

    # Exclude the target session from training.

    training = prices[:-1]

    actual_price = float(prices[-1])

    results = []

    for model_name in ["LSTM", "Random Forest"]:

        model = PriceModel(model_name).fit(training)

        predicted_price = float(
            model.predict(
                training[-LOOKBACK:]
            )[0]
        )

        difference = predicted_price - actual_price

        absolute_error = abs(difference)

        percentage_error = (
            absolute_error / actual_price
        ) * 100

        results.append({
            "Model": model_name,
            "Predicted Price": predicted_price,
            "Actual Price": actual_price,
            "Difference": difference,
            "Absolute Error": absolute_error,
            "Error (%)": percentage_error
        })

    return pd.DataFrame(results)


def calculate_garch(prices, horizon):

    prices = validate_prices(prices)

    returns = (
        pd.Series(prices)
        .pct_change()
        .dropna()
        * 100
    )

    if returns.std() <= 0:
        raise ValueError("Historical prices have no variation.")

    model = arch_model(
        returns,
        mean="Constant",
        vol="GARCH",
        p=1,
        q=1,
        dist="normal",
        rescale=False
    )

    fitted = model.fit(disp="off")

    if fitted.convergence_flag != 0:
        raise ValueError("GARCH model did not converge.")

    variance = (
        fitted.forecast(
            horizon=horizon,
            reindex=False
        )
        .variance.iloc[-1]
        .to_numpy()
    )

    if (
        not np.all(np.isfinite(variance))
        or np.any(variance < 0)
    ):
        raise ValueError("Invalid volatility forecast.")

    volatility = np.sqrt(variance)

    return {
        "volatility": volatility,
        "omega": float(fitted.params.get("omega", 0)),
        "alpha": float(fitted.params.get("alpha[1]", 0)),
        "beta": float(fitted.params.get("beta[1]", 0)),
        "aic": float(fitted.aic),
        "bic": float(fitted.bic)
    }
