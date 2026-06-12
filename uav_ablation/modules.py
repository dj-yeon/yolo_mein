from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn


def _autopad(kernel_size: int, dilation: int = 1) -> int:
    effective = dilation * (kernel_size - 1) + 1
    return effective // 2


class WeightedAdd(nn.Module):
    """Normalized learnable fusion for equal-shaped feature maps."""

    def __init__(self, inputs: int = 2, epsilon: float = 1e-4) -> None:
        super().__init__()
        if inputs < 2:
            raise ValueError("WeightedAdd requires at least two inputs")
        self.weights = nn.Parameter(torch.ones(inputs, dtype=torch.float32))
        self.epsilon = float(epsilon)

    def forward(self, features: Sequence[torch.Tensor]) -> torch.Tensor:
        if len(features) != self.weights.numel():
            raise ValueError(f"Expected {self.weights.numel()} features, got {len(features)}")
        reference_shape = features[0].shape
        if any(feature.shape != reference_shape for feature in features[1:]):
            shapes = [tuple(feature.shape) for feature in features]
            raise ValueError(f"WeightedAdd inputs must have identical shapes, got {shapes}")
        positive = torch.relu(self.weights)
        normalized = positive / (positive.sum() + self.epsilon)
        return torch.stack(
            [weight * feature for weight, feature in zip(normalized, features, strict=True)],
            dim=0,
        ).sum(dim=0)


class DSConv(nn.Module):
    """Depthwise 3x3 convolution followed by pointwise 1x1 convolution."""

    def __init__(
        self,
        c1: int,
        c2: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int | None = None,
        groups: int = 1,
        dilation: int = 1,
        activation: bool | nn.Module = True,
    ) -> None:
        super().__init__()
        if groups != 1:
            raise ValueError("DSConv does not accept an additional groups value")
        padding = _autopad(kernel_size, dilation) if padding is None else padding
        if isinstance(activation, nn.Module):
            act1 = activation
            act2 = activation
        elif activation:
            act1 = nn.SiLU(inplace=True)
            act2 = nn.SiLU(inplace=True)
        else:
            act1 = nn.Identity()
            act2 = nn.Identity()
        try:
            from ultralytics.nn.modules import Conv

            self.depthwise = Conv(
                c1,
                c1,
                kernel_size,
                stride,
                padding,
                g=c1,
                d=dilation,
                act=act1,
            )
            self.pointwise = Conv(c1, c2, 1, 1, act=act2)
        except ImportError:
            self.depthwise = nn.Sequential(
                nn.Conv2d(
                    c1,
                    c1,
                    kernel_size,
                    stride,
                    padding,
                    dilation=dilation,
                    groups=c1,
                    bias=False,
                ),
                nn.BatchNorm2d(c1),
                act1,
            )
            self.pointwise = nn.Sequential(
                nn.Conv2d(c1, c2, 1, 1, 0, bias=False),
                nn.BatchNorm2d(c2),
                act2,
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pointwise(self.depthwise(x))
