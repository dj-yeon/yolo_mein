from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from ultralytics.utils.loss import DFLoss, v8DetectionLoss
from ultralytics.utils.metrics import bbox_iou
from ultralytics.utils.tal import bbox2dist

from .box_math import (
    adaptive_nwd_weight,
    normalized_target_size,
    normalized_wasserstein_loss,
    scaled_nwd_constant,
)


@dataclass(frozen=True)
class BoxLossConfig:
    mode: str = "adaptive"
    tau: float = 0.025
    k: float = 8.0
    fixed_alpha: float = 0.5
    nwd_constant: float | None = None
    nwd_constant_ratio: float | None = 0.02
    epsilon: float = 1e-9

    @classmethod
    def from_dict(cls, raw: dict | None) -> "BoxLossConfig":
        raw = raw or {}
        config = cls(
            mode=str(raw.get("mode", "adaptive")).lower(),
            tau=float(raw.get("tau", 0.025)),
            k=float(raw.get("k", 8.0)),
            fixed_alpha=float(raw.get("fixed_alpha", 0.5)),
            nwd_constant=(
                float(raw["nwd_constant"])
                if raw.get("nwd_constant") is not None
                else None
            ),
            nwd_constant_ratio=(
                float(raw["nwd_constant_ratio"])
                if raw.get("nwd_constant_ratio") is not None
                else (None if raw.get("nwd_constant") is not None else 0.02)
            ),
            epsilon=float(raw.get("epsilon", 1e-9)),
        )
        if config.mode not in {"ciou", "nwd", "fixed", "adaptive"}:
            raise ValueError(f"Unsupported box loss mode: {config.mode}")
        if not 0.0 <= config.fixed_alpha <= 1.0:
            raise ValueError("fixed_alpha must be between 0 and 1")
        if config.tau <= 0 or config.k <= 0:
            raise ValueError("tau and k must be positive")
        if config.nwd_constant is not None and config.nwd_constant <= 0:
            raise ValueError("nwd_constant must be positive")
        if config.nwd_constant_ratio is not None and config.nwd_constant_ratio <= 0:
            raise ValueError("nwd_constant_ratio must be positive")
        if config.nwd_constant is None and config.nwd_constant_ratio is None:
            raise ValueError("Set nwd_constant or nwd_constant_ratio")
        return config


class AdaptiveBboxLoss(nn.Module):
    """CIoU/NWD box loss with unchanged distribution focal loss."""

    def __init__(self, reg_max: int, config: BoxLossConfig) -> None:
        super().__init__()
        self.dfl_loss = DFLoss(reg_max) if reg_max > 1 else None
        self.config = config

    def _alpha(self, target_boxes_px: torch.Tensor, image_area: torch.Tensor) -> torch.Tensor:
        count = target_boxes_px.shape[0]
        if self.config.mode == "nwd":
            return target_boxes_px.new_ones(count)
        if self.config.mode == "fixed":
            return target_boxes_px.new_full((count,), self.config.fixed_alpha)
        if self.config.mode == "ciou":
            return target_boxes_px.new_zeros(count)
        size = normalized_target_size(target_boxes_px, image_area)
        return adaptive_nwd_weight(size, self.config.tau, self.config.k, self.config.epsilon)

    def _nwd_constant(self, image_area: torch.Tensor) -> float | torch.Tensor:
        if self.config.nwd_constant_ratio is not None:
            return scaled_nwd_constant(image_area, self.config.nwd_constant_ratio)
        assert self.config.nwd_constant is not None
        return self.config.nwd_constant

    def forward(
        self,
        pred_dist: torch.Tensor,
        pred_bboxes: torch.Tensor,
        anchor_points: torch.Tensor,
        target_bboxes: torch.Tensor,
        target_scores: torch.Tensor,
        target_scores_sum: torch.Tensor,
        fg_mask: torch.Tensor,
        imgsz: torch.Tensor,
        stride_tensor: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        weight = target_scores.sum(-1)[fg_mask]
        pred_fg = pred_bboxes[fg_mask]
        target_fg = target_bboxes[fg_mask]

        ciou = bbox_iou(pred_fg, target_fg, xywh=False, CIoU=True).squeeze(-1)
        ciou_loss = 1.0 - ciou

        expanded_stride = stride_tensor.view(1, -1, 1).expand(pred_bboxes.shape[0], -1, -1)
        stride_fg = expanded_stride[fg_mask]
        pred_px = pred_fg * stride_fg
        target_px = target_fg * stride_fg
        image_area = imgsz.to(device=target_px.device, dtype=target_px.dtype).prod()
        nwd_loss = normalized_wasserstein_loss(
            pred_px,
            target_px,
            self._nwd_constant(image_area),
            self.config.epsilon,
        )

        alpha = self._alpha(target_px, image_area)
        mixed = alpha * nwd_loss + (1.0 - alpha) * ciou_loss
        loss_box = (mixed * weight).sum() / target_scores_sum

        if self.dfl_loss:
            target_ltrb = bbox2dist(anchor_points, target_bboxes, self.dfl_loss.reg_max - 1)
            loss_dfl = self.dfl_loss(
                pred_dist[fg_mask].view(-1, self.dfl_loss.reg_max),
                target_ltrb[fg_mask],
            )
            loss_dfl = (loss_dfl * weight.unsqueeze(-1)).sum() / target_scores_sum
        else:
            loss_dfl = pred_dist.new_zeros(())
        return loss_box, loss_dfl


class SizeAdaptiveDetectionLoss(v8DetectionLoss):
    """Ultralytics detection criterion with a configurable box-regression term."""

    box_loss_config = BoxLossConfig()

    def __init__(self, model: torch.nn.Module, tal_topk: int = 10, tal_topk2: int | None = None):
        super().__init__(model, tal_topk=tal_topk, tal_topk2=tal_topk2)
        self.bbox_loss = AdaptiveBboxLoss(self.reg_max, self.box_loss_config).to(self.device)
