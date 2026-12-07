"""Data cleaning and train/test split.

Run as a script to build the processed dataset from the raw one:

    python -m src.data_preparation
"""

import pandas as pd
from sklearn.model_selection import train_test_split

from src import config


def load_raw_data(path=config.RAW_DATA_PATH):
    """Load the original dataset."""
    return pd.read_csv(path)


def clean_data(df):
    """Prepare the raw dataset for modelling.

    - drops ``customer_id`` (an identifier with no predictive value);
    - encodes ``gender`` as 0 (Female) / 1 (Male);
    - one-hot encodes ``country`` with France as the reference category.
    """
    df = df.drop(columns=["customer_id"])
    df["gender"] = df["gender"].map({"Female": 0, "Male": 1})
    df = pd.get_dummies(df, columns=["country"], drop_first=True, dtype=int)
    return df


def prepare_data(raw_path=config.RAW_DATA_PATH, processed_path=config.PROCESSED_DATA_PATH):
    """Clean the raw dataset, save it to ``data/processed`` and return it."""
    df = clean_data(load_raw_data(raw_path))
    processed_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(processed_path, index=False)
    return df


def load_processed_data(path=config.PROCESSED_DATA_PATH):
    """Load the processed dataset, creating it from the raw data if it does not exist yet."""
    if not path.exists():
        return prepare_data(processed_path=path)
    return pd.read_csv(path)


def split_data(df):
    """Stratified 80/20 train/test split, identical for every model.

    Returns ``X_train, X_test, y_train, y_test``.
    """
    X = df.drop(columns=[config.TARGET])
    y = df[config.TARGET]
    return train_test_split(
        X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE, stratify=y
    )


if __name__ == "__main__":
    data = prepare_data()
    print(f"Processed dataset saved to {config.PROCESSED_DATA_PATH}")
    print(f"Shape: {data.shape} | churn rate: {data[config.TARGET].mean():.1%}")
