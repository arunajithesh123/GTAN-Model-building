"""Explore IEEE-CIS fraud detection training data."""

from pathlib import Path

import pandas as pd

DATA_DIR = Path("/Users/arunajithesh/Downloads/ieee-fraud-detection")


def explore_dataframe(name: str, df: pd.DataFrame) -> None:
    print(f"\n{'=' * 60}")
    print(name)
    print("=" * 60)

    print(f"\nShape: {df.shape[0]:,} rows x {df.shape[1]} columns")

    print("\nColumn names:")
    for col in df.columns:
        print(f"  {col}")

    print("\nDtypes:")
    print(df.dtypes.to_string())

    missing = df.isna().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    print("\nMissing value counts:")
    if missing.empty:
        print("  (none)")
    else:
        for col, count in missing.items():
            pct = 100 * count / len(df)
            print(f"  {col}: {count:,} ({pct:.2f}%)")


def main() -> None:
    train_txn = pd.read_csv(DATA_DIR / "train_transaction.csv")
    train_id = pd.read_csv(DATA_DIR / "train_identity.csv")

    explore_dataframe("train_transaction.csv", train_txn)
    explore_dataframe("train_identity.csv", train_id)

    print(f"\n{'=' * 60}")
    print("isFraud class balance (train_transaction)")
    print("=" * 60)
    counts = train_txn["isFraud"].value_counts().sort_index()
    total = len(train_txn)
    for label, count in counts.items():
        pct = 100 * count / total
        print(f"  {label}: {count:,} ({pct:.2f}%)")
    print(f"  Total: {total:,}")


if __name__ == "__main__":
    main()
