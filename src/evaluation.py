"""
src/evaluation.py

Shared evaluation utilities: confusion matrices, classification reports,
per-client accuracy bar charts, and the 3-way comparison plot
(Centralized vs Federated-IID vs Federated-Non-IID). All numbers are
computed dynamically from model predictions -- nothing here is hardcoded.
"""

import json
import os

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

from src.data_loader import ACTIVITY_MAP

CLASS_NAMES = [ACTIVITY_MAP[i] for i in sorted(ACTIVITY_MAP)]


def evaluate_and_save(model, X_test, y_test_onehot, results_dir, tag="model"):
    """
    Runs predictions, computes confusion matrix + classification report,
    saves both a PNG heatmap and a JSON metrics file to results_dir.
    """
    os.makedirs(results_dir, exist_ok=True)

    y_true = np.argmax(y_test_onehot, axis=1)
    y_pred_probs = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASS_NAMES))))
    report = classification_report(
        y_true, y_pred, target_names=CLASS_NAMES, output_dict=True, zero_division=0
    )

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.title(f"Confusion Matrix — {tag}")
    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, f"{tag}_confusion_matrix.png"), dpi=150)
    plt.close()

    with open(os.path.join(results_dir, f"{tag}_classification_report.json"), "w") as f:
        json.dump(report, f, indent=2)

    accuracy = float(report["accuracy"])
    return {"accuracy": accuracy, "report": report, "confusion_matrix": cm.tolist()}


def save_training_history(history, results_dir, tag="model"):
    """Saves Keras History.history (loss/accuracy curves) as JSON + PNG."""
    os.makedirs(results_dir, exist_ok=True)
    with open(os.path.join(results_dir, f"{tag}_history.json"), "w") as f:
        json.dump(history.history, f, indent=2)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history.history["loss"], label="train")
    if "val_loss" in history.history:
        axes[0].plot(history.history["val_loss"], label="val")
    axes[0].set_title("Loss"); axes[0].legend()

    axes[1].plot(history.history["accuracy"], label="train")
    if "val_accuracy" in history.history:
        axes[1].plot(history.history["val_accuracy"], label="val")
    axes[1].set_title("Accuracy"); axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, f"{tag}_training_curves.png"), dpi=150)
    plt.close()


def save_federated_round_history(tracker, results_dir, tag="federated"):
    """
    Saves per-round aggregate accuracy AND per-client accuracy curves
    from a MetricsTracker (see src/server.py) so we can compare IID vs
    Non-IID convergence, and inspect individual client behavior.
    """
    os.makedirs(results_dir, exist_ok=True)

    payload = {
        "rounds": tracker.rounds,
        "aggregate_accuracy": tracker.aggregate_accuracy,
        "per_client_accuracy": tracker.per_client_accuracy,
    }
    with open(os.path.join(results_dir, f"{tag}_round_history.json"), "w") as f:
        json.dump(payload, f, indent=2)

    plt.figure(figsize=(8, 5))
    for cid, accs in tracker.per_client_accuracy.items():
        plt.plot(tracker.rounds, accs, marker="o", alpha=0.6, label=f"Client {cid}")
    plt.plot(tracker.rounds, tracker.aggregate_accuracy, marker="o",
              linewidth=2.5, color="black", label="Global (weighted avg)")
    plt.xlabel("Communication Round")
    plt.ylabel("Accuracy")
    plt.title(f"Per-Client vs Global Accuracy — {tag}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, f"{tag}_per_client_curves.png"), dpi=150)
    plt.close()

    return payload


def plot_comparison_matrix(results: dict, save_path: str):
    """
    results: {"Centralized": acc, "Federated IID": acc, "Federated Non-IID": acc}
    Bar chart comparing final accuracy across the 3 core experiments.
    """
    labels = list(results.keys())
    values = list(results.values())

    plt.figure(figsize=(7, 5))
    bars = plt.bar(labels, values, color=["#4C72B0", "#55A868", "#C44E52"])
    for bar, v in zip(bars, values):
        plt.text(bar.get_x() + bar.get_width() / 2, v + 0.01, f"{v:.3f}",
                  ha="center", fontweight="bold")
    plt.ylim(0, 1.05)
    plt.ylabel("Test Accuracy")
    plt.title("Centralized vs Federated (IID) vs Federated (Non-IID)")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
