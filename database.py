
from pathlib import Path
import sqlite3
import json
import pandas as pd

from preprocess import ROOT, OUT

# Project paths
ROOT = Path(ROOT)
OUT = Path(OUT)

OUTPUTS = ROOT / "outputs"
DB_PATH = ROOT / "marketpulse.db"


# Database connection
def get_connection():
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    return connection


# Import CSV files into database
def import_csv(connection, file_path, table_name):

    if not file_path.exists():
        print(f"File not found: {file_path}")
        return

    data = pd.read_csv(file_path)

    data.to_sql(
        table_name,
        connection,
        if_exists="replace",
        index=False
    )

    print(
        f"{table_name}: "
        f"{len(data)} records imported successfully"
    )


# Import model performance results
def import_metrics(connection):

    metrics_file = OUTPUTS / "metrics.json"

    if not metrics_file.exists():
        print("metrics.json not found")
        return

    with open(
        metrics_file,
        "r",
        encoding="utf-8"
    ) as file:

        metrics = json.load(file)

    rows = []

    for model, values in metrics.items():

        if not isinstance(values, dict):
            continue

        accuracy = values.get(
            "Direction_Accuracy"
        )

        if accuracy is None:
            accuracy = values.get(
                "Next_Day_Direction_Accuracy"
            )

        rows.append({
            "Model": model,
            "MAE": values.get("MAE"),
            "RMSE": values.get("RMSE"),
            "Direction_Accuracy": accuracy,
            "Forecast_Points": values.get(
                "Forecast_Points"
            ),
            "Note": values.get("Note")
        })

    if not rows:
        print("No model metrics found")
        return

    data = pd.DataFrame(rows)

    data.to_sql(
        "model_metrics",
        connection,
        if_exists="replace",
        index=False
    )

    print(
        f"model_metrics: "
        f"{len(data)} records imported successfully"
    )


# Initialize the database
def initialize_database():

    connection = get_connection()

    try:

        print("=" * 55)
        print("MARKETPULSE DATABASE INITIALIZATION")
        print("=" * 55)

        # Historical stock data
        import_csv(
            connection,
            OUT,
            "stock_data"
        )

        # Stock price predictions
        import_csv(
            connection,
            OUTPUTS / "predictions.csv",
            "predictions"
        )

        # GARCH volatility forecasts
        import_csv(
            connection,
            OUTPUTS / "garch_forecast.csv",
            "garch_forecasts"
        )

        # Model evaluation results
        import_metrics(connection)

        connection.commit()

        print("\nDatabase created successfully!")
        print(f"Database location: {DB_PATH}")

    finally:

        connection.close()


# Display database tables
def verify_database():

    connection = get_connection()

    try:

        tables = connection.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type='table' "
            "ORDER BY name"
        ).fetchall()

        print("\nDATABASE TABLES")
        print("-" * 55)

        for table in tables:

            table_name = table["name"]

            safe_name = table_name.replace('"', '""')

            count = connection.execute(
                f'SELECT COUNT(*) FROM "{safe_name}"'
            ).fetchone()[0]

            print(
                f"{table_name}: {count} records"
            )

    finally:

        connection.close()


if __name__ == "__main__":

    initialize_database()
    verify_database()
