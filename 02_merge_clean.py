"""Merge transaction and identity tables, impute missing values, and save."""

from pathlib import Path

import pandas as pd

DATA_DIR = Path("./data")


def fill_missing(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    numeric_cols = df.select_dtypes(include="number").columns
    categorical_cols = df.select_dtypes(include=["object", "string"]).columns

    for col in numeric_cols:
        df[col] = df[col].fillna(df[col].median())

    for col in categorical_cols:
        df[col] = df[col].fillna("unknown")

    return df


def main() -> None:
    train_txn = pd.read_csv(DATA_DIR / "train_transaction.csv")
    train_id = pd.read_csv(DATA_DIR / "train_identity.csv")

    print(f"train_transaction shape: {train_txn.shape}")
    print(f"train_identity shape:  {train_id.shape}")

    merged = train_txn.merge(train_id, on="TransactionID", how="left")
    print(f"merged shape:          {merged.shape}")

    cleaned = fill_missing(merged)
    remaining_nulls = cleaned.isna().sum().sum()
    print(f"remaining nulls:       {remaining_nulls:,}")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(DATA_DIR / "merged_train.csv", index=False)
    print(f"Saved to {DATA_DIR / 'merged_train.csv'}")


if __name__ == "__main__":
    main()
