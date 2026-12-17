from collections import deque
from pathlib import Path
from zipfile import ZipFile
from tempfile import TemporaryDirectory
from prepare_fraud_dataset import prepare_fraud_dataset

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
HISTORY = ["prior_orders_last_7d", "avg_payment_value", "max_installments_hist", "credit_card_ratio"]


def customer_history(df, cutoff):
    window = pd.Timedelta(days=7)
    states = {}

    def features(customer, time):
        recent, count, amount, maximum, cards = states[customer]
        while recent and recent[0] < time - window:
            recent.popleft()
        return len(recent), amount / count, maximum, cards / count

    def snapshot():
        return pd.DataFrame(
            [(key, *features(key, cutoff)) for key in states],
            columns=["customer_id", *HISTORY],
        )

    rows = []
    online = None
    for order in df.itertuples(index=False):
        if online is None and order.event_timestamp >= cutoff:
            online = snapshot()
        key = order.customer_unique_id
        if key in states:
            rows.append(features(key, order.event_timestamp))
        else:
            rows.append((0, 0.0, 0, 0.0))
            states[key] = (deque(), 0, 0.0, 0, 0)
        recent, count, amount, maximum, cards = states[key]
        recent.append(order.event_timestamp)
        states[key] = (recent, count + 1, amount + order.total_payment_value,
                       max(maximum, order.max_installments), cards + order.has_credit_card)
    if online is None or online.empty:
        raise ValueError("Дата разделения должна находиться внутри периода заказов")
    df[HISTORY] = pd.DataFrame(rows, columns=HISTORY)
    online["event_timestamp"] = cutoff
    online["created_timestamp"] = cutoff
    return online


def main():
    out = ROOT / "dvc_pipeline/data"
    params = yaml.safe_load((ROOT / "dvc_pipeline/params.yaml").read_text())
    cutoff = pd.Timestamp(params["split"]["test_cutoff_date"], tz="UTC")
    with TemporaryDirectory() as tmp, ZipFile(ROOT / "common/olist.zip") as archive:
        for table in ["orders", "customers", "order_items", "order_payments", "products", "sellers"]:
            archive.extract(f"olist_{table}_dataset.csv", tmp)
        train_df, test_df = prepare_fraud_dataset(Path(tmp), Path(tmp), params["split"]["random_seed"])
    orders = pd.concat([train_df, test_df], ignore_index=True)
    orders["event_timestamp"] = pd.to_datetime(orders.order_purchase_timestamp, utc=True)
    orders = orders.sort_values(["event_timestamp", "order_id"]).reset_index(drop=True)
    online = customer_history(orders, cutoff)
    out.mkdir(exist_ok=True, parents=True)
    train = orders.event_timestamp < cutoff
    orders[train].to_parquet(out / "train_fraud.parquet", index=False)
    orders[~train].to_parquet(out / "test_fraud.parquet", index=False)
    online.to_parquet(out / "customer_features.parquet", index=False)


if __name__ == "__main__":
    main()
