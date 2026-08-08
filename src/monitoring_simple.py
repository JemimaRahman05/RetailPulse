import logging
import os

os.makedirs("reports", exist_ok=True)

logging.basicConfig(
    filename="reports/app.log",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)


def log_prediction(model_name, input_data, output):
    logging.info(
        f"Model={model_name} | Input={input_data} | Output={output}"
    )


def log_drift_check(status, details=""):
    logging.info(
        f"Drift check={status} | {details}"
    )