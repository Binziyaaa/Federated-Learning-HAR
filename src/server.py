"""
src/server.py

FedAvg strategy configuration and the simulation runner that drives
communication rounds. Tracks per-round, per-client metrics so we can
later plot each client's individual accuracy trajectory (not just the
aggregate), per the project's requirement to evaluate per-client
activity predictions.
"""

from typing import Dict, List

import flwr as fl
import numpy as np
from flwr.common import Metrics

from src.client import make_client_fn
from src.model import build_1d_cnn, get_model_weights, set_model_weights


class MetricsTracker:
    """Collects per-round aggregate + per-client metrics as training runs."""

    def __init__(self):
        self.rounds: List[int] = []
        self.aggregate_accuracy: List[float] = []
        self.aggregate_loss: List[float] = []
        self.per_client_accuracy: Dict[int, List[float]] = {}
        self.central_accuracy: List[float] = []  # held-out global-test accuracy per round
        self.final_weights = None

    def record_round(self, server_round, agg_loss, agg_acc, client_metrics):
        self.rounds.append(server_round)
        self.aggregate_loss.append(agg_loss)
        self.aggregate_accuracy.append(agg_acc)
        for cid, acc in client_metrics.items():
            self.per_client_accuracy.setdefault(cid, []).append(acc)

    def record_central(self, accuracy):
        self.central_accuracy.append(accuracy)


TRACKER = MetricsTracker()


def weighted_average(metrics: List[tuple]) -> Metrics:
    """
    Flower calls this with a list of (num_examples, metrics_dict) tuples
    returned by each client's evaluate(). We compute the example-weighted
    average accuracy (the standard FedAvg-style aggregation) AND stash the
    raw per-client numbers into TRACKER for later per-client plotting.
    """
    total_examples = sum(n for n, _ in metrics)
    weighted_acc = sum(n * m["accuracy"] for n, m in metrics) / total_examples

    client_acc = {int(m["client_id"]): float(m["accuracy"]) for _, m in metrics}
    TRACKER.record_round(
        server_round=len(TRACKER.rounds) + 1,
        agg_loss=None,
        agg_acc=weighted_acc,
        client_metrics=client_acc,
    )
    return {"accuracy": weighted_acc}


def make_central_evaluate_fn(X_global_test, y_global_test):
    """
    Builds a Flower `evaluate_fn(server_round, parameters, config)` that
    Flower calls SERVER-SIDE after each round's aggregation, using a
    held-out global test set the clients never trained on. This is what
    lets us report one global-model accuracy curve comparable to the
    centralized baseline, and to recover the final trained weights.
    """
    eval_model = build_1d_cnn()

    def evaluate_fn(server_round, parameters, config):
        set_model_weights(eval_model, parameters)
        loss, accuracy = eval_model.evaluate(X_global_test, y_global_test, verbose=0)
        TRACKER.record_central(float(accuracy))
        TRACKER.final_weights = parameters
        return float(loss), {"accuracy": float(accuracy)}

    return evaluate_fn


def build_strategy(num_clients: int, fraction_fit=1.0, fraction_evaluate=1.0,
                    evaluate_fn=None):
    initial_model = build_1d_cnn()
    initial_parameters = fl.common.ndarrays_to_parameters(get_model_weights(initial_model))

    strategy = fl.server.strategy.FedAvg(
        fraction_fit=fraction_fit,
        fraction_evaluate=fraction_evaluate,
        min_fit_clients=num_clients,
        min_evaluate_clients=num_clients,
        min_available_clients=num_clients,
        evaluate_metrics_aggregation_fn=weighted_average,
        evaluate_fn=evaluate_fn,
        initial_parameters=initial_parameters,
    )
    return strategy


def run_federated_simulation(client_partitions: dict, num_rounds=10,
                              local_epochs=1, batch_size=32,
                              client_resources=None,
                              global_test_data=None):
    """
    Launches a Flower simulation with `len(client_partitions)` simulated
    clients for `num_rounds` communication rounds of FedAvg.

    Returns
    -------
    history : flwr.server.history.History
    tracker : MetricsTracker  (per-round aggregate + per-client accuracy)
    """
    global TRACKER
    TRACKER = MetricsTracker()  # reset for this run

    num_clients = len(client_partitions)
    client_fn = make_client_fn(client_partitions, local_epochs, batch_size)

    evaluate_fn = None
    if global_test_data is not None:
        X_global_test, y_global_test = global_test_data
        evaluate_fn = make_central_evaluate_fn(X_global_test, y_global_test)

    strategy = build_strategy(num_clients, evaluate_fn=evaluate_fn)

    if client_resources is None:
        client_resources = {"num_cpus": 1, "num_gpus": 0}

    return run_native_fedavg(client_partitions, num_rounds, local_epochs, batch_size, global_test_data)


def run_native_fedavg(client_partitions: dict, num_rounds=10,
                      local_epochs=1, batch_size=32,
                      global_test_data=None):
    global TRACKER
    TRACKER = MetricsTracker()

    from src.client import HARFlowerClient

    clients = {
        cid: HARFlowerClient(client_id=cid, local_data=d, local_epochs=local_epochs, batch_size=batch_size)
        for cid, d in client_partitions.items()
    }

    init_model = build_1d_cnn()
    current_weights = get_model_weights(init_model)

    evaluate_fn = None
    if global_test_data is not None:
        X_gt, y_gt = global_test_data
        evaluate_fn = make_central_evaluate_fn(X_gt, y_gt)
        evaluate_fn(0, current_weights, {})

    for r in range(1, num_rounds + 1):
        print(f"  Communication Round {r}/{num_rounds}...")
        client_weights_list = []
        client_eval_results = []

        for cid, client in clients.items():
            updated_weights, num_examples, fit_metrics = client.fit(current_weights, {})
            loss, test_examples, eval_metrics = client.evaluate(updated_weights, {})
            client_weights_list.append((updated_weights, num_examples))
            client_eval_results.append((test_examples, eval_metrics))

        total_fit_examples = sum(n for _, n in client_weights_list)
        aggregated_weights = []
        num_layers = len(current_weights)
        for layer_idx in range(num_layers):
            layer_sum = sum(w[layer_idx] * n for w, n in client_weights_list)
            aggregated_weights.append(layer_sum / total_fit_examples)

        current_weights = aggregated_weights
        weighted_average(client_eval_results)
        if evaluate_fn is not None:
            evaluate_fn(r, current_weights, {})

    return None, TRACKER


def run_native_fedprox(client_partitions: dict, num_rounds=15,
                       local_epochs=2, batch_size=32, mu=0.01, lr=0.001,
                       global_test_data=None):
    """
    Executes FedProx simulation across clients.
    Clients optimize: L_CE(w) + (mu / 2) * ||w - w^t||^2
    Server aggregates updates via weighted averaging.
    """
    global TRACKER
    TRACKER = MetricsTracker()

    from src.client import HARFedProxClient

    clients = {
        cid: HARFedProxClient(
            client_id=cid, local_data=d,
            local_epochs=local_epochs, batch_size=batch_size,
            mu=mu, lr=lr
        )
        for cid, d in client_partitions.items()
    }

    init_model = build_1d_cnn()
    current_weights = get_model_weights(init_model)

    evaluate_fn = None
    if global_test_data is not None:
        X_gt, y_gt = global_test_data
        evaluate_fn = make_central_evaluate_fn(X_gt, y_gt)
        evaluate_fn(0, current_weights, {})

    for r in range(1, num_rounds + 1):
        print(f"  [FedProx mu={mu}] Communication Round {r}/{num_rounds}...")
        client_weights_list = []
        client_eval_results = []

        for cid, client in clients.items():
            updated_weights, num_examples, fit_metrics = client.fit(current_weights, {})
            loss, test_examples, eval_metrics = client.evaluate(updated_weights, {})
            client_weights_list.append((updated_weights, num_examples))
            client_eval_results.append((test_examples, eval_metrics))

        total_fit_examples = sum(n for _, n in client_weights_list)
        aggregated_weights = []
        num_layers = len(current_weights)
        for layer_idx in range(num_layers):
            layer_sum = sum(w[layer_idx] * n for w, n in client_weights_list)
            aggregated_weights.append(layer_sum / total_fit_examples)

        current_weights = aggregated_weights
        weighted_average(client_eval_results)
        if evaluate_fn is not None:
            evaluate_fn(r, current_weights, {})

    return None, TRACKER

