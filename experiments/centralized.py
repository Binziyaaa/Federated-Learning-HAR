"""
experiments/centralized.py

Baseline: a single 1D CNN trained on the entire pooled dataset (all
subjects/clients combined). This is the "gold standard" accuracy ceiling
that federated learning is compared against.

Run:
    python3 -m experiments.centralized
"""

import os
import sys

if "KERAS_BACKEND" not in os.environ:
    os.environ["KERAS_BACKEND"] = "torch"

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

try:
    from tensorflow.keras.callbacks import EarlyStopping
except ImportError:
    from keras.callbacks import EarlyStopping

from src.data_loader import load_combined_dataset
from src.evaluation import evaluate_and_save, save_training_history
from src.model import build_1d_cnn
from src.preprocessing import prepare_centralized_data
from src.utils import models_path, results_path, save_run_config, set_global_seed

RESULTS_DIR = results_path("centralized")
MODEL_SAVE_PATH = models_path("centralized_model.keras")

CONFIG = {
    "epochs": 40,
    "batch_size": 32,
    "test_size": 0.2,
    "val_size": 0.1,
    "seed": 42,
}


def main():
    set_global_seed(CONFIG["seed"])
    save_run_config(CONFIG, "centralized")

    print("[1/4] Loading combined dataset (train + test pooled)...")
    X, y, _subj = load_combined_dataset()
    print(f"  Total samples: {X.shape[0]}")

    print("[2/4] Preprocessing (normalize + split)...")
    data = prepare_centralized_data(
        X, y, test_size=CONFIG["test_size"], val_size=CONFIG["val_size"],
        random_state=CONFIG["seed"],
    )
    print(f"  Train: {data['X_train'].shape[0]} | "
          f"Val: {data['X_val'].shape[0]} | "
          f"Test: {data['X_test'].shape[0]}")

    print("[3/4] Training centralized 1D CNN...")
    model = build_1d_cnn()
    early_stop = EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True)
    history = model.fit(
        data["X_train"], data["y_train"],
        validation_data=(data["X_val"], data["y_val"]),
        epochs=CONFIG["epochs"], batch_size=CONFIG["batch_size"],
        callbacks=[early_stop], verbose=2,
    )
    save_training_history(history, RESULTS_DIR, tag="centralized")

    print("[4/4] Evaluating on held-out test set...")
    metrics = evaluate_and_save(model, data["X_test"], data["y_test"],
                                 RESULTS_DIR, tag="centralized")
    print(f"  Test accuracy: {metrics['accuracy']:.4f}")

    os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)
    model.save(MODEL_SAVE_PATH)
    print(f"  Model saved to {MODEL_SAVE_PATH}")


if __name__ == "__main__":
    main()
