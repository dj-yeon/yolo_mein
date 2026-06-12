from __future__ import annotations

from .modules import DSConv, WeightedAdd


def register_ultralytics_extensions(loss: dict | None = None):
    """Register project modules in Ultralytics' YAML parser for this process."""
    import ultralytics.nn.tasks as tasks

    from .losses import BoxLossConfig, SizeAdaptiveDetectionLoss

    # These parser slots already have the required channel bookkeeping:
    # CBFuse returns the final input channel count; GhostConv receives c1/c2.
    tasks.CBFuse = WeightedAdd
    tasks.GhostConv = DSConv

    config = BoxLossConfig.from_dict(loss)
    if config.mode != "ciou":
        SizeAdaptiveDetectionLoss.box_loss_config = config
        tasks.v8DetectionLoss = SizeAdaptiveDetectionLoss
    return config
