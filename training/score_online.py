import os
from pathlib import Path

import mlflow
import pandas as pd
from feast import FeatureStore

from promote_model import REGISTERED_MODEL_NAME
from train_optuna import FEATURE_COLS

ROOT = Path(__file__).resolve().parents[1]
HISTORY = [
    "prior_orders_last_7d", "avg_payment_value", "max_installments_hist", "credit_card_ratio"
]


def score(customer_id, order):
    store = FeatureStore(repo_path=str(ROOT / "feature_store"))
    history = store.get_online_features(
        features=[f"customer_activity_features:{name}" for name in HISTORY],
        entity_rows=[{"customer_id": customer_id}],
    ).to_dict()
    features = dict(order)
    for name in HISTORY:
        value = history[name][0]
        if value is None:
            raise ValueError(f"В Redis нет признака {name} для {customer_id}")
        features[name] = value
    frame = pd.DataFrame([features])[FEATURE_COLS].astype(
        {"order_hour": "int32", "order_dayofweek": "int32"}
    )
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    model = mlflow.pyfunc.load_model(f"models:/{REGISTERED_MODEL_NAME}@Champion")
    return float(model.predict(frame)[0])


if __name__ == "__main__":
    order = pd.read_parquet(ROOT / "dvc_pipeline/data/test_fraud.parquet").query("avg_payment_value > 0").iloc[0]
    print(f"Оценка риска мошенничества = {score(order.customer_unique_id, order.to_dict()):.4f}")
