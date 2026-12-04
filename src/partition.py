"""
src/partition.py

Partitions the FULL combined UCI HAR dataset across NUM_CLIENTS simulated
devices, under two regimes:

  - IID:      each client gets a random, class-balanced slice of the data.
  - Non-IID:  each client gets a label-skewed slice (Dirichlet-based),
              mimicking that a real person's phone mostly captures a
              handful of activities they actually perform often.

Every sample in the dataset is assigned to exactly one client -- the
whole dataset is partitioned, not just the training split -- so that
per-client evaluation reflects each simulated user's own data.
"""

import numpy as np

NUM_CLIENTS = 5
RANDOM_STATE = 42


def partition_iid(X, y, num_clients=NUM_CLIENTS, random_state=RANDOM_STATE):
    """
    Shuffles the full dataset and splits it into `num_clients` equally
    sized, class-balanced shards (stratified by label).
    """
    rng = np.random.RandomState(random_state)
    client_indices = {i: [] for i in range(num_clients)}

    classes = np.unique(y)
    for c in classes:
        c_idx = np.where(y == c)[0]
        rng.shuffle(c_idx)
        splits = np.array_split(c_idx, num_clients)
        for i, split in enumerate(splits):
            client_indices[i].extend(split.tolist())

    partitions = {}
    for i in range(num_clients):
        idx = np.array(client_indices[i])
        rng.shuffle(idx)
        partitions[i] = (X[idx], y[idx])
    return partitions


def partition_non_iid(X, y, num_clients=NUM_CLIENTS, alpha=0.3,
                       random_state=RANDOM_STATE):
    """
    Label-skew Non-IID partitioning using a Dirichlet distribution over
    classes per client (the standard approach in FL literature, e.g.
    McMahan et al. / Hsu et al. "Measuring the Effects of Non-Identical
    Data Distribution for Federated Visual Classification").

    A LOWER alpha => MORE skew (clients concentrate on fewer classes).
    alpha=0.3 gives a strong, viva-demonstrable skew while still
    guaranteeing every client receives some data for every class,
    since alpha > 0 keeps all Dirichlet draws strictly positive.
    """
    rng = np.random.RandomState(random_state)
    classes = np.unique(y)
    client_indices = {i: [] for i in range(num_clients)}

    for c in classes:
        c_idx = np.where(y == c)[0]
        rng.shuffle(c_idx)

        # Dirichlet draw -> proportion of class c's samples per client
        proportions = rng.dirichlet(alpha=[alpha] * num_clients)
        # convert proportions to cumulative split points
        split_points = (np.cumsum(proportions) * len(c_idx)).astype(int)[:-1]
        splits = np.split(c_idx, split_points)

        for i, split in enumerate(splits):
            client_indices[i].extend(split.tolist())

    partitions = {}
    for i in range(num_clients):
        idx = np.array(client_indices[i])
        rng.shuffle(idx)
        partitions[i] = (X[idx], y[idx])
    return partitions


def summarize_partition(partitions: dict, activity_map: dict) -> "pandas.DataFrame":
    """Builds a (clients x classes) count table for reporting/plotting."""
    import pandas as pd
    classes = sorted(activity_map.keys())
    rows = []
    for client_id, (_, y_client) in partitions.items():
        row = {"client": f"Client {client_id}"}
        for c in classes:
            row[activity_map[c]] = int(np.sum(y_client == c))
        row["total"] = len(y_client)
        rows.append(row)
    return pd.DataFrame(rows).set_index("client")
