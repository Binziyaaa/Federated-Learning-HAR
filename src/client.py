"""
src/client.py

Flower client wrapping one simulated device's local 1D CNN. Each client
holds only its own local partition (never sees other clients' data) and
exposes fit()/evaluate() as required by the Flower NumPyClient interface.
"""

import flwr as fl
import numpy as np

from src.model import build_1d_cnn, get_model_weights, set_model_weights


class HARFlowerClient(fl.client.NumPyClient):
    def __init__(self, client_id, local_data: dict, local_epochs=1, batch_size=32):
        self.client_id = client_id
        self.X_train = local_data["X_train"]
        self.y_train = local_data["y_train"]
        self.X_test = local_data["X_test"]
        self.y_test = local_data["y_test"]
        self.local_epochs = local_epochs
        self.batch_size = batch_size
        self.model = build_1d_cnn()

    def get_parameters(self, config):
        return get_model_weights(self.model)

    def fit(self, parameters, config):
        set_model_weights(self.model, parameters)
        history = self.model.fit(
            self.X_train, self.y_train,
            epochs=self.local_epochs,
            batch_size=self.batch_size,
            verbose=0,
        )
        return (
            get_model_weights(self.model),
            len(self.X_train),
            {
                "client_id": self.client_id,
                "train_loss": float(history.history["loss"][-1]),
                "train_accuracy": float(history.history["accuracy"][-1]),
            },
        )

    def evaluate(self, parameters, config):
        set_model_weights(self.model, parameters)
        loss, accuracy = self.model.evaluate(self.X_test, self.y_test, verbose=0)
        return (
            float(loss),
            len(self.X_test),
            {"client_id": self.client_id, "accuracy": float(accuracy)},
        )


def make_client_fn(client_partitions: dict, local_epochs=1, batch_size=32):
    """
    Returns a `client_fn(cid)` factory as required by Flower's simulation
    API, closing over the pre-built per-client preprocessed datasets.
    """
    def client_fn(cid: str) -> fl.client.Client:
        local_data = client_partitions[int(cid)]
        return HARFlowerClient(
            client_id=int(cid),
            local_data=local_data,
            local_epochs=local_epochs,
            batch_size=batch_size,
        ).to_client()

    return client_fn


class HARFedProxClient:
    """
    FedProx Client with proximal penalty term:
    loss = CrossEntropy(w; x, y) + (mu / 2) * ||w - w^t||^2
    This restricts local updates from drifting too far from the global model w^t,
    especially under severe non-IID label skew.
    """
    def __init__(self, client_id, local_data: dict, local_epochs=1, batch_size=32, mu=0.01, lr=0.001):
        import torch
        self.torch = torch
        self.client_id = client_id
        self.X_train = local_data["X_train"]
        self.y_train = local_data["y_train"]
        self.X_test = local_data["X_test"]
        self.y_test = local_data["y_test"]
        self.local_epochs = local_epochs
        self.batch_size = batch_size
        self.mu = mu
        self.lr = lr
        self.model = build_1d_cnn()

    def get_parameters(self, config=None):
        return get_model_weights(self.model)

    def fit(self, parameters, config=None):
        set_model_weights(self.model, parameters)
        # Snapshot global model weights on trainable variables
        global_tensors = [v.value.detach().clone() for v in self.model.trainable_variables]
        optimizer = self.torch.optim.Adam([v.value for v in self.model.trainable_variables], lr=self.lr)
        
        n_samples = len(self.X_train)
        last_loss = 0.0
        
        for epoch in range(self.local_epochs):
            indices = np.random.permutation(n_samples)
            for start_idx in range(0, n_samples, self.batch_size):
                end_idx = min(start_idx + self.batch_size, n_samples)
                batch_indices = indices[start_idx:end_idx]
                
                bx = self.torch.tensor(self.X_train[batch_indices], dtype=self.torch.float32)
                by = self.torch.tensor(self.y_train[batch_indices], dtype=self.torch.float32)
                
                preds = self.model(bx, training=True)
                ce_loss = -self.torch.mean(
                    self.torch.sum(by * self.torch.log(self.torch.clamp(preds, min=1e-7, max=1.0)), dim=-1)
                )
                
                prox_term = 0.0
                for var, g_w in zip(self.model.trainable_variables, global_tensors):
                    prox_term = prox_term + self.torch.sum((var.value - g_w) ** 2)
                
                total_loss = ce_loss + (self.mu / 2.0) * prox_term
                
                optimizer.zero_grad()
                total_loss.backward()
                optimizer.step()
                last_loss = float(total_loss.item())

        return (
            get_model_weights(self.model),
            n_samples,
            {
                "client_id": self.client_id,
                "train_loss": last_loss,
            },
        )

    def evaluate(self, parameters, config=None):
        set_model_weights(self.model, parameters)
        loss, accuracy = self.model.evaluate(self.X_test, self.y_test, verbose=0)
        return (
            float(loss),
            len(self.X_test),
            {"client_id": self.client_id, "accuracy": float(accuracy)},
        )

