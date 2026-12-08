"""Data loading and reproducibility utilities."""

import numpy as np
import pandas as pd
import torch

from config import SEED, TEST_PATH, TRAIN_PATH


def set_seed(seed: int = SEED) -> None:
    """Set random seeds for NumPy and PyTorch."""
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_data(train_data_path: str = TRAIN_PATH, test_data_path: str = TEST_PATH):
    """Load train and test CSVs, returning X_train, y_train, X_test, and test_ids."""
    print("\n" + "=" * 50)
    print("LOADING DATA")
    print("=" * 50)

    train_data = pd.read_csv(train_data_path)
    test_data = pd.read_csv(test_data_path)

    train_drop_cols = [col for col in ("id", "target") if col in train_data.columns]
    X_train = train_data.drop(columns=train_drop_cols).values
    y_train = train_data["target"].values

    test_ids = test_data["id"].values if "id" in test_data.columns else None
    test_drop_cols = [col for col in ("id", "target") if col in test_data.columns]
    X_test = test_data.drop(columns=test_drop_cols).values if test_drop_cols else test_data.values

    print(f"Samples = {X_train.shape[0]}, features = {X_train.shape[1]}")
    print(f"Test data: {X_test.shape[0]} samples, {X_test.shape[1]} features")
    print(f"Number of missing values : {np.sum(np.isnan(X_train))}")
    print(f"Number of each class : {np.bincount(y_train)}")

    return X_train, y_train, X_test, test_ids
