"""Pixel-space normalized Wasserstein regression for normalized cxcywh."""

import math
import torch


def nwd_regression_loss(pred, target, image_size, constant=33.0):
    if not math.isfinite(constant) or constant <= 0:
        raise ValueError("NWD constant must be finite and positive")
    if pred.shape != target.shape or pred.ndim != 2 or pred.shape[-1] != 4:
        raise ValueError("NWD expects paired [N,4] normalized cxcywh boxes")
    if pred.shape[0] == 0:
        return pred.float().sum() * 0.0
    h, w = image_size
    # Width and height use their actual independent pixel scales.
    # Gaussian covariance uses half width and half height.
    scale = pred.new_tensor([w, h, w / 2, h / 2], dtype=torch.float32)
    delta = (pred.float() - target.float()) * scale
    # vector_norm has a defined zero gradient at exact equality.
    distance = torch.linalg.vector_norm(delta, ord=2, dim=-1)
    return (-torch.expm1(-distance / float(constant))).mean()
