"""
src/utils.py

Small shared helpers: reproducibility seeding, path resolution, and a
lightweight JSON config save/load so each experiment's run configuration
(rounds, epochs, alpha, etc.) is logged alongside its results.
"""

import json
import os
import random

if "KERAS_BACKEND" not in os.environ:
    os.environ["KERAS_BACKEND"] = "torch"

import numpy as np

PROJECT_ROOT = os.path.join(os.path.dirname(__file__), "..")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")


def set_global_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
    except ImportError:
        pass


def save_run_config(config: dict, results_subdir: str, filename="run_config.json"):
    out_dir = os.path.join(RESULTS_DIR, results_subdir)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, filename), "w") as f:
        json.dump(config, f, indent=2)


def results_path(*parts) -> str:
    return os.path.join(RESULTS_DIR, *parts)


def models_path(*parts) -> str:
    return os.path.join(MODELS_DIR, *parts)
