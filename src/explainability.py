"""
src/explainability.py

1D Grad-CAM (Gradient-weighted Class Activation Mapping) for Time-Series HAR.
Calculates which temporal timesteps (out of 128) and which sensor channels (out of 9)
influence the deep neural network's activity prediction the most.
"""

import numpy as np
import torch
import torch.nn.functional as F

SENSOR_CHANNELS = [
    "Body Acc X", "Body Acc Y", "Body Acc Z",
    "Body Gyro X", "Body Gyro Y", "Body Gyro Z",
    "Total Acc X", "Total Acc Y", "Total Acc Z"
]


def find_target_conv_layer(model):
    """Finds the last Conv1D layer in the Keras Sequential model."""
    target_layer = None
    for layer in reversed(model.layers):
        if "conv1d" in layer.name.lower():
            target_layer = layer
            break
    if target_layer is None:
        raise ValueError("No Conv1D layer found in the model architecture.")
    return target_layer


def compute_1d_gradcam(model, sample_window: np.ndarray, target_class: int = None) -> dict:
    """
    Computes 1D Grad-CAM activation heatmap along the 128 timesteps and
    gradient-based channel attribution across the 9 sensor channels.

    Parameters
    ----------
    model : Keras Sequential Model with PyTorch backend
    sample_window : np.ndarray
        Array of shape (128, 9) or (1, 128, 9)
    target_class : int, optional
        Target class index (0-5). If None, defaults to the model's top predicted class.

    Returns
    -------
    dict with keys:
        - predicted_class: int
        - predicted_probability: float
        - all_probabilities: list of float
        - temporal_cam: np.ndarray of shape (128,) with values in [0, 1]
        - channel_importance: np.ndarray of shape (9,)
        - channel_names: list of str
    """
    if sample_window.ndim == 2:
        sample_window = np.expand_dims(sample_window, axis=0)

    target_layer = find_target_conv_layer(model)

    activations = []

    def forward_hook(module, inp, outp):
        activations.append(outp)

    hook_handle = target_layer.register_forward_hook(forward_hook)

    # Convert input to PyTorch tensor with gradient tracking
    x_tensor = torch.tensor(sample_window.astype(np.float32), requires_grad=True)

    try:
        preds = model(x_tensor)
        if target_class is None:
            target_class = int(torch.argmax(preds[0]).item())

        score = preds[0, target_class]

        feature_maps = activations[0]
        feature_maps.retain_grad()

        # Backward pass
        score.backward()

        grads = feature_maps.grad  # shape: (1, L_feat, C_feat) e.g. (1, 64, 128)

        # Global average pooling of gradients across temporal dimension (dim=1)
        weights = torch.mean(grads, dim=1, keepdim=True)  # (1, 1, C_feat)

        # Weighted combination of feature maps
        cam = torch.sum(weights * feature_maps, dim=-1)  # (1, L_feat)
        cam = F.relu(cam)  # Only positive influence

        # Upsample linearly to original 128 timesteps
        cam_upsampled = F.interpolate(
            cam.unsqueeze(1), size=sample_window.shape[1], mode="linear", align_corners=False
        ).squeeze()

        cam_np = cam_upsampled.detach().cpu().numpy()
        cam_min, cam_max = float(cam_np.min()), float(cam_np.max())
        if cam_max - cam_min > 1e-8:
            cam_norm = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_norm = np.zeros_like(cam_np)

        # Channel attribution via input gradient magnitude
        if x_tensor.grad is not None:
            input_grad = torch.abs(x_tensor.grad).squeeze(0)  # (128, 9)
            channel_attr = torch.mean(input_grad, dim=0).detach().cpu().numpy()
            sum_attr = float(np.sum(channel_attr))
            if sum_attr > 1e-8:
                channel_norm = channel_attr / sum_attr
            else:
                channel_norm = np.ones(9) / 9.0
        else:
            channel_norm = np.ones(9) / 9.0

        all_probs = preds[0].detach().cpu().numpy().tolist()

        return {
            "predicted_class": target_class,
            "predicted_probability": float(all_probs[target_class]),
            "all_probabilities": all_probs,
            "temporal_cam": cam_norm,
            "channel_importance": channel_norm,
            "channel_names": SENSOR_CHANNELS,
        }

    finally:
        hook_handle.remove()
