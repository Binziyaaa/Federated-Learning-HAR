"""
src/preprocessing.py

Preprocessing utilities shared by centralized and federated pipelines:
  - Per-channel z-score normalization (fit on train, applied everywhere)
  - Label re-indexing (1..6 -> 0..5) and one-hot encoding
  - Local train/test split helper used per-client
"""

import numpy as np
from sklearn.model_selection import train_test_split
from src.data_loader import NUM_CLASSES


class ChannelNormalizer:
    """Fits mean/std per sensor channel on a reference set, applies to any set."""

    def __init__(self):
        self.mean_ = None
        self.std_ = None

    def fit(self, X: np.ndarray) -> "ChannelNormalizer":
        # X: (N, T, C) -> compute stats per channel C
        self.mean_ = X.mean(axis=(0, 1), keepdims=True)
        self.std_ = X.std(axis=(0, 1), keepdims=True) + 1e-8
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None:
            raise RuntimeError("Normalizer not fitted yet.")
        return (X - self.mean_) / self.std_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


def encode_labels(y_raw: np.ndarray) -> np.ndarray:
    """Converts 1-indexed UCI labels (1..6) to one-hot (0..5)."""
    y_zero_indexed = (y_raw - 1).astype(int)
    return np.eye(NUM_CLASSES, dtype=np.float32)[y_zero_indexed]


def prepare_centralized_data(X, y, test_size=0.2, val_size=0.1, random_state=42):
    """
    Full centralized preprocessing pipeline.

    Splits the combined dataset into train/val/test, fits normalization
    ONLY on train, and returns one-hot encoded labels.
    """
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    val_ratio = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_ratio, random_state=random_state, stratify=y_temp
    )

    normalizer = ChannelNormalizer().fit(X_train)
    X_train = normalizer.transform(X_train)
    X_val = normalizer.transform(X_val)
    X_test = normalizer.transform(X_test)

    return {
        "X_train": X_train, "y_train": encode_labels(y_train),
        "X_val": X_val, "y_val": encode_labels(y_val),
        "X_test": X_test, "y_test": encode_labels(y_test),
        "normalizer": normalizer,
    }


def prepare_client_data(X_client, y_client, normalizer: ChannelNormalizer,
                         test_size=0.2, random_state=42):
    """
    Preprocesses ONE client's local partition using a normalizer that was
    fit globally (simulating that all devices ship with the same fixed
    feature-scaling calibration -- normalization is not learned per-client).

    Splits the client's own data into a local train/test set so we can
    report per-client accuracy (per the project requirement that each
    client's activity predictions are evaluated individually).
    """
    classes, counts = np.unique(y_client, return_counts=True)
    stratify = y_client if (len(classes) > 1 and np.min(counts) >= 2) else None
    X_train, X_test, y_train, y_test = train_test_split(
        X_client, y_client, test_size=test_size,
        random_state=random_state, stratify=stratify
    )
    X_train = normalizer.transform(X_train)
    X_test = normalizer.transform(X_test)
    return {
        "X_train": X_train, "y_train": encode_labels(y_train),
        "X_test": X_test, "y_test": encode_labels(y_test),
    }
