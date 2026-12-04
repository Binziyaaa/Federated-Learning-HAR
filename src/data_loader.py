"""
src/data_loader.py

Dataset loading & inspection utilities for the UCI HAR dataset.
Loads raw Inertial Signals (9 channels) + activity labels + subject IDs.
No normalization/windowing happens here -- that lives in preprocessing.py.
"""

import os
import numpy as np

DATA_ROOT = os.path.join(os.path.dirname(__file__), "..", "data", "UCI_HAR")

SIGNAL_NAMES = [
    "body_acc_x", "body_acc_y", "body_acc_z",
    "body_gyro_x", "body_gyro_y", "body_gyro_z",
    "total_acc_x", "total_acc_y", "total_acc_z",
]

ACTIVITY_MAP = {
    1: "WALKING",
    2: "WALKING_UPSTAIRS",
    3: "WALKING_DOWNSTAIRS",
    4: "SITTING",
    5: "STANDING",
    6: "LAYING",
}
NUM_CLASSES = len(ACTIVITY_MAP)


def _load_signal_file(split: str, signal_name: str) -> np.ndarray:
    path = os.path.join(DATA_ROOT, split, "Inertial Signals", f"{signal_name}_{split}.txt")
    return np.loadtxt(path)


def load_raw_signals(split: str) -> np.ndarray:
    """Returns array of shape (num_samples, 128, 9)."""
    assert split in ("train", "test"), "split must be 'train' or 'test'"
    channel_arrays = [_load_signal_file(split, name) for name in SIGNAL_NAMES]
    return np.stack(channel_arrays, axis=-1)


def load_labels(split: str) -> np.ndarray:
    path = os.path.join(DATA_ROOT, split, f"y_{split}.txt")
    return np.loadtxt(path).astype(int).flatten()


def load_subjects(split: str) -> np.ndarray:
    path = os.path.join(DATA_ROOT, split, f"subject_{split}.txt")
    return np.loadtxt(path).astype(int).flatten()


def load_full_dataset():
    """Loads train and test splits into a dict of numpy arrays."""
    return {
        "X_train": load_raw_signals("train"),
        "y_train": load_labels("train"),
        "subj_train": load_subjects("train"),
        "X_test": load_raw_signals("test"),
        "y_test": load_labels("test"),
        "subj_test": load_subjects("test"),
    }


def load_combined_dataset():
    """
    Combines train + test splits into one pool.

    The project partitions the FULL dataset across clients (not just the
    official train split), so each simulated client gets its own local
    train/test slice and per-client evaluation is meaningful.

    Returns
    -------
    X : (N, 128, 9) float64
    y : (N,) int   (1-indexed activity labels, 1..6)
    subj : (N,) int
    """
    d = load_full_dataset()
    X = np.concatenate([d["X_train"], d["X_test"]], axis=0)
    y = np.concatenate([d["y_train"], d["y_test"]], axis=0)
    subj = np.concatenate([d["subj_train"], d["subj_test"]], axis=0)
    return X, y, subj


def inspect_dataset():
    print("=" * 70)
    print("UCI HAR DATASET INSPECTION")
    print("=" * 70)

    data = load_full_dataset()
    X_train, y_train, subj_train = data["X_train"], data["y_train"], data["subj_train"]
    X_test, y_test, subj_test = data["X_test"], data["y_test"], data["subj_test"]

    print("\n[1] SAMPLE COUNTS")
    print(f"  Train samples : {X_train.shape[0]}")
    print(f"  Test samples  : {X_test.shape[0]}")
    print(f"  Total samples : {X_train.shape[0] + X_test.shape[0]}")

    print("\n[2] FEATURE DIMENSIONALITY / SENSOR ARRAY SHAPES")
    print(f"  X_train shape : {X_train.shape}   (samples, timesteps, channels)")
    print(f"  X_test shape  : {X_test.shape}")
    print(f"  Channels ({len(SIGNAL_NAMES)}): {SIGNAL_NAMES}")
    print(f"  Timesteps per window: {X_train.shape[1]}")

    print("\n[3] CLASS DISTRIBUTION")
    for split_name, y in [("Train", y_train), ("Test", y_test)]:
        print(f"\n  -- {split_name} --")
        vals, counts = np.unique(y, return_counts=True)
        total = counts.sum()
        for v, c in zip(vals, counts):
            label = ACTIVITY_MAP.get(v, f"UNKNOWN({v})")
            pct = 100 * c / total
            print(f"    {label:<20} count={c:<6} ({pct:5.2f}%)")

    print("\n[4] SUBJECT (CLIENT-CANDIDATE) INFO")
    print(f"  Unique subjects in train: {len(np.unique(subj_train))}")
    print(f"  Unique subjects in test : {len(np.unique(subj_test))}")

    print("\n[5] MISSING VALUE VERIFICATION & DTYPE CHECKS")
    print(f"  NaNs in X_train : {np.isnan(X_train).sum()}")
    print(f"  NaNs in X_test  : {np.isnan(X_test).sum()}")
    print(f"  X_train dtype   : {X_train.dtype}")
    print(f"  y_train dtype   : {y_train.dtype}")
    print(f"  X value range   : min={X_train.min():.4f}, max={X_train.max():.4f}")

    print("\n" + "=" * 70)
    print("INSPECTION COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    inspect_dataset()
