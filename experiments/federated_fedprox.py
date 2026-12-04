"""
experiments/federated_fedprox.py

Federated 1D CNN, 5 clients, Non-IID (Dirichlet alpha=0.3) partitioning,
FedProx aggregation with proximal regularization term (mu = 0.01).
Directly benchmarks against FedAvg Non-IID to demonstrate mitigation of client drift.

Run:
    python -m experiments.federated_fedprox
"""

import json
import os
import sys

if "KERAS_BACKEND" not in os.environ:
    os.environ["KERAS_BACKEND"] = "torch"

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from sklearn.model_selection import train_test_split

from src.data_loader import ACTIVITY_MAP, load_combined_dataset
from src.evaluation import evaluate_and_save, save_federated_round_history
from src.model import build_1d_cnn, set_model_weights
from src.partition import NUM_CLIENTS, partition_non_iid, summarize_partition
from src.preprocessing import ChannelNormalizer, encode_labels, prepare_client_data
from src.server import run_native_fedprox
from src.utils import results_path, save_run_config, set_global_seed

RESULTS_DIR = results_path("federated_fedprox")

CONFIG = {
    "num_clients": NUM_CLIENTS,
    "num_rounds": 15,
    "local_epochs": 2,
    "batch_size": 32,
    "global_test_size": 0.15,
    "client_local_test_size": 0.2,
    "dirichlet_alpha": 0.3,
    "mu": 0.01,
    "lr": 0.001,
    "seed": 42,
}


def main():
    set_global_seed(CONFIG["seed"])
    os.makedirs(RESULTS_DIR, exist_ok=True)
    save_run_config(CONFIG, "federated_fedprox")

    print("[1/5] Loading combined dataset...")
    X, y, _subj = load_combined_dataset()

    print("[2/5] Carving out held-out GLOBAL test set...")
    X_pool, X_global_test, y_pool, y_global_test = train_test_split(
        X, y, test_size=CONFIG["global_test_size"],
        random_state=CONFIG["seed"], stratify=y,
    )
    normalizer = ChannelNormalizer().fit(X_pool)
    X_global_test_norm = normalizer.transform(X_global_test)
    y_global_test_onehot = encode_labels(y_global_test)
    print(f"  Pool: {X_pool.shape[0]} | Global test: {X_global_test.shape[0]}")

    print(f"[3/5] Partitioning pool across {CONFIG['num_clients']} clients "
          f"(Non-IID Dirichlet alpha={CONFIG['dirichlet_alpha']})...")
    raw_partitions = partition_non_iid(
        X_pool, y_pool, num_clients=CONFIG["num_clients"],
        alpha=CONFIG["dirichlet_alpha"], random_state=CONFIG["seed"],
    )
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

    print(f"[4/5] Running FedProx simulation (mu={CONFIG['mu']}) for {CONFIG['num_rounds']} rounds...")
    _, tracker = run_native_fedprox(
        client_partitions,
        num_rounds=CONFIG["num_rounds"],
        local_epochs=CONFIG["local_epochs"],
        batch_size=CONFIG["batch_size"],
        mu=CONFIG["mu"],
        lr=CONFIG["lr"],
        global_test_data=(X_global_test_norm, y_global_test_onehot),
    )

    print("[5/5] Saving FedProx round history and final metrics...")
    save_federated_round_history(tracker, RESULTS_DIR, tag="federated_fedprox")

    final_model = build_1d_cnn()
    set_model_weights(final_model, tracker.final_weights)
    metrics = evaluate_and_save(final_model, X_global_test_norm, y_global_test_onehot,
                                 RESULTS_DIR, tag="federated_fedprox")
    print(f"  Final global test accuracy (FedProx): {metrics['accuracy']:.4f}")

    per_client_final = {}
    for cid, d in client_partitions.items():
        set_model_weights(final_model, tracker.final_weights)
        _, acc = final_model.evaluate(d["X_test"], d["y_test"], verbose=0)
        per_client_final[f"Client {cid}"] = float(acc)
        print(f"  Client {cid} local-test accuracy: {acc:.4f}")

    with open(os.path.join(RESULTS_DIR, "per_client_final_accuracy.json"), "w") as f:
        json.dump(per_client_final, f, indent=2)

    # Save trained FedProx model
    models_dir = os.path.join(os.path.dirname(__file__), "..", "models")
    os.makedirs(models_dir, exist_ok=True)
    model_save_path = os.path.join(models_dir, "federated_fedprox_model.keras")
    final_model.save(model_save_path)
    print(f"  Saved FedProx model to {model_save_path}")


if __name__ == "__main__":
    main()
