from __future__ import annotations

import math

import torch


def xyxy_to_center_wh(boxes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    top_left, bottom_right = boxes.chunk(2, dim=-1)
    wh = (bottom_right - top_left).clamp_min(0)
    center = (top_left + bottom_right) / 2
    return center, wh


def normalized_target_size(target_xyxy_px: torch.Tensor, image_area: torch.Tensor) -> torch.Tensor:
    _, wh = xyxy_to_center_wh(target_xyxy_px)
    area = wh[..., 0] * wh[..., 1]
    return torch.sqrt((area / image_area).clamp_min(0))


def adaptive_nwd_weight(
    normalized_size: torch.Tensor,
    tau: float,
    k: float,
    epsilon: float = 1e-9,
) -> torch.Tensor:
    log_tau = math.log(tau)
    return torch.sigmoid(k * (log_tau - torch.log(normalized_size + epsilon)))


def scaled_nwd_constant(image_area: torch.Tensor, ratio: float) -> torch.Tensor:
    return ratio * torch.sqrt(image_area)


def normalized_wasserstein_loss(
    predicted_xyxy_px: torch.Tensor,
    target_xyxy_px: torch.Tensor,
    constant: float | torch.Tensor,
    epsilon: float = 1e-9,
) -> torch.Tensor:
    pred_center, pred_wh = xyxy_to_center_wh(predicted_xyxy_px)
    target_center, target_wh = xyxy_to_center_wh(target_xyxy_px)
    center_distance = (pred_center - target_center).square().sum(dim=-1)
    size_distance = ((pred_wh - target_wh) / 2).square().sum(dim=-1)
    wasserstein = torch.sqrt(center_distance + size_distance + epsilon)
    return 1.0 - torch.exp(-wasserstein / constant)
