"""
experiments/compare_all.py

Run AFTER centralized.py, federated_iid.py, and federated_non_iid.py have
all completed. Reads each experiment's saved classification report and
produces the final 3-way comparison bar chart used in the report/viva.

Run:
    python3 -m experiments.compare_all
"""

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.evaluation import plot_comparison_matrix
from src.utils import results_path

TAGS = {
    "Centralized": ("centralized", "centralized_classification_report.json"),
    "Federated IID": ("federated_iid", "federated_iid_classification_report.json"),
    "Federated Non-IID": ("federated_non_iid", "federated_non_iid_classification_report.json"),
}


def main():
    results = {}
    for label, (subdir, filename) in TAGS.items():
        path = results_path(subdir, filename)
        if not os.path.exists(path):
            print(f"  [!] Missing: {path} -- run that experiment first. Skipping.")
            continue
        with open(path) as f:
            report = json.load(f)
        results[label] = report["accuracy"]

    if len(results) < 2:
        print("Need at least 2 completed experiments to compare. Exiting.")
        return

    save_path = results_path("comparison_matrix.png")
    plot_comparison_matrix(results, save_path)

    print("\nFINAL COMPARISON")
    for label, acc in results.items():
        print(f"  {label:<22}: {acc:.4f}")
    print(f"\nSaved chart to {save_path}")


if __name__ == "__main__":
    main()
