"""Label-encode categoricals, scale numerics, and build node feature matrix."""

from pathlib import Path

import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

DATA_DIR = Path("./data")


def main() -> None:
    df = pd.read_csv(DATA_DIR / "merged_train.csv")

    transaction_id = df["TransactionID"]
    is_fraud = df["isFraud"]
    features = df.drop(columns=["TransactionID", "isFraud"])

    categorical_cols = features.select_dtypes(include="object").columns
    for col in categorical_cols:
        le = LabelEncoder()
        features[col] = le.fit_transform(features[col].astype(str))

    numeric_cols = features.select_dtypes(include="number").columns
    scaler = MinMaxScaler()
    features[numeric_cols] = scaler.fit_transform(features[numeric_cols])

    result = pd.concat(
        [transaction_id, is_fraud, features],
        axis=1,
    )

    print(f"Final shape: {result.shape}")
    print("\nFirst 3 rows:")
    print(result.head(3).to_string())

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    result.to_csv(DATA_DIR / "node_features.csv", index=False)
    print(f"\nSaved to {DATA_DIR / 'node_features.csv'}")


if __name__ == "__main__":
    main()
