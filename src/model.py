"""
src/model.py

1D CNN architecture for HAR, shared identically by centralized and
federated experiments so comparisons are apples-to-apples.
"""

import os
if "KERAS_BACKEND" not in os.environ:
    os.environ["KERAS_BACKEND"] = "torch"

try:
    from tensorflow.keras import layers, models, optimizers
except ImportError:
    from keras import layers, models, optimizers

from src.data_loader import NUM_CLASSES

INPUT_SHAPE = (128, 9)  # (timesteps, channels)


def build_1d_cnn(input_shape=INPUT_SHAPE, num_classes=NUM_CLASSES,
                  learning_rate=1e-3) -> models.Model:
    """
    Compact 1D CNN:
      Conv1D -> BN -> ReLU  (x2, increasing filters)
      MaxPool -> Dropout
      Conv1D -> BN -> ReLU
      GlobalAveragePooling1D
      Dense -> Dropout -> Softmax

    Kept intentionally small: federated clients train on limited local
    data per round, so a lightweight model converges faster and is less
    prone to overfitting under Non-IID partitions.
    """
    model = models.Sequential([
        layers.Input(shape=input_shape),

        layers.Conv1D(32, kernel_size=5, padding="same", activation=None),
        layers.BatchNormalization(),
        layers.Activation("relu"),

        layers.Conv1D(64, kernel_size=5, padding="same", activation=None),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.MaxPooling1D(pool_size=2),
        layers.Dropout(0.3),

        layers.Conv1D(128, kernel_size=3, padding="same", activation=None),
        layers.BatchNormalization(),
        layers.Activation("relu"),

        layers.GlobalAveragePooling1D(),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.4),
        layers.Dense(num_classes, activation="softmax"),
    ], name="har_1d_cnn")

    model.compile(
        optimizer=optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def get_model_weights(model):
    return model.get_weights()


def set_model_weights(model, weights):
    model.set_weights(weights)
