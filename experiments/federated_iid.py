"""
experiments/federated_iid.py

Federated 1D CNN, 5 clients, IID partitioning, FedAvg aggregation.
Each client trains locally on its own class-balanced shard; only weights
are exchanged with the server. Reports both:
  - a global-model accuracy curve on a held-out central test set
    (comparable to the centralized baseline), and
  - per-client local-test accuracy each round (per-user evaluation).

Run:
    python3 -m experiments.federated_iid
"""

import os
import sys

if "KERAS_BACKEND" not in os.environ:
    os.environ["KERAS_BACKEND"] = "torch"

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from sklearn.model_selection import train_test_split

from src.data_loader import ACTIVITY_MAP, load_combined_dataset
from src.evaluation import evaluate_and_save, plot_comparison_matrix, save_federated_round_history
from src.model import build_1d_cnn, set_model_weights
from src.partition import NUM_CLIENTS, partition_iid, summarize_partition
from src.preprocessing import ChannelNormalizer, encode_labels, prepare_client_data
from src.server import run_federated_simulation
from src.utils import results_path, save_run_config, set_global_seed

RESULTS_DIR = results_path("federated_iid")

CONFIG = {
    "num_clients": NUM_CLIENTS,
    "num_rounds": 15,
    "local_epochs": 2,
    "batch_size": 32,
    "global_test_size": 0.15,   # held out BEFORE partitioning, never seen by any client
    "client_local_test_size": 0.2,
    "seed": 42,
}


def main():
    set_global_seed(CONFIG["seed"])
    save_run_config(CONFIG, "federated_iid")
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("[1/5] Loading combined dataset...")
    X, y, _subj = load_combined_dataset()

    print("[2/5] Carving out a held-out GLOBAL test set (never sent to clients)...")
    X_pool, X_global_test, y_pool, y_global_test = train_test_split(
        X, y, test_size=CONFIG["global_test_size"],
        random_state=CONFIG["seed"], stratify=y,
    )
    normalizer = ChannelNormalizer().fit(X_pool)
    X_global_test_norm = normalizer.transform(X_global_test)
    y_global_test_onehot = encode_labels(y_global_test)
    print(f"  Pool: {X_pool.shape[0]} | Global test: {X_global_test.shape[0]}")

    print(f"[3/5] Partitioning pool across {CONFIG['num_clients']} clients (IID)...")
    raw_partitions = partition_iid(X_pool, y_pool, num_clients=CONFIG["num_clients"],
                                    random_state=CONFIG["seed"])
    summary = summarize_partition(raw_partitions, ACTIVITY_MAP)
    print(summary)
    summary.to_csv(os.path.join(RESULTS_DIR, "client_class_distribution.csv"))

    client_partitions = {
        cid: prepare_client_data(Xc, yc, normalizer,
                                  test_size=CONFIG["client_local_test_size"],
                                  random_state=CONFIG["seed"])
        for cid, (Xc, yc) in raw_partitions.items()
    }
    for cid, d in client_partitions.items():
        print(f"  Client {cid}: local_train={d['X_train'].shape[0]}, "
              f"local_test={d['X_test'].shape[0]}")

    print(f"[4/5] Running FedAvg simulation for {CONFIG['num_rounds']} rounds...")
    history, tracker = run_federated_simulation(
        client_partitions,
        num_rounds=CONFIG["num_rounds"],
        local_epochs=CONFIG["local_epochs"],
        batch_size=CONFIG["batch_size"],
        global_test_data=(X_global_test_norm, y_global_test_onehot),
    )

    print("[5/5] Saving round history, per-client curves, final evaluation...")
    save_federated_round_history(tracker, RESULTS_DIR, tag="federated_iid")

    final_model = build_1d_cnn()
    set_model_weights(final_model, tracker.final_weights)
    metrics = evaluate_and_save(final_model, X_global_test_norm, y_global_test_onehot,
                                 RESULTS_DIR, tag="federated_iid")
    print(f"  Final global test accuracy (IID): {metrics['accuracy']:.4f}")

    # Per-client FINAL local-test accuracy (not just curve) for the report table
    per_client_final = {}
    for cid, d in client_partitions.items():
        set_model_weights(final_model, tracker.final_weights)
        _, acc = final_model.evaluate(d["X_test"], d["y_test"], verbose=0)
        per_client_final[f"Client {cid}"] = float(acc)
        print(f"  Client {cid} local-test accuracy: {acc:.4f}")

    import json
    with open(os.path.join(RESULTS_DIR, "per_client_final_accuracy.json"), "w") as f:
        json.dump(per_client_final, f, indent=2)


if __name__ == "__main__":
    main()
