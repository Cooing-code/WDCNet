"""Simple registries for models, datasets, and schedulers."""
from __future__ import annotations

from typing import Any, Callable, Dict


class Registry:
    def __init__(self, name: str) -> None:
        self.name = name
        self._fns: Dict[str, Callable[..., Any]] = {}

    def register(self, key: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def deco(fn: Callable[..., Any]) -> Callable[..., Any]:
            k = key.lower().strip()
            if k in self._fns:
                # allow overriding intentionally for testing/configs
                pass
            self._fns[k] = fn
            return fn
        return deco

    def get(self, key: str) -> Callable[..., Any]:
        k = key.lower().strip()
        if k not in self._fns:
            raise KeyError(f"{self.name} registry has no entry for '{key}'")
        return self._fns[k]

    def has(self, key: str) -> bool:
        return key.lower().strip() in self._fns


MODEL_REGISTRY = Registry("model")
DATASET_REGISTRY = Registry("dataset")
SCHEDULER_REGISTRY = Registry("scheduler")


# Default registrations wired to existing builders (imported lazily to avoid cycles)
@MODEL_REGISTRY.register("wdc_net")
def _build_wdc_net(model_cfg: Dict, fusion_cfg: Dict | None, **kwargs: Any):
    from wdcnet.models.wdc_net import build_wdcnet_from_configs
    from wdcnet.models.encoders.resnet import BasicResNetEncoder
    from wdcnet.models.encoders.tv_resnet import TVResNet18Encoder
    from wdcnet.models.encoders.tv_resnet import TVResNet34Encoder
    from wdcnet.models.encoders.wrpb_resnet import WRPBResNetEncoder

    encoder_cfg: Dict | None = kwargs.get("encoder_cfg")
    encoder_cls = BasicResNetEncoder
    name = str((encoder_cfg or {}).get("name", "")).lower()
    block = str((encoder_cfg or {}).get("block", "")).lower()

    if name in ("tv_resnet18", "resnet18_tv", "torchvision_resnet18"):
        name = "resnet18"
    if name in ("tv_resnet", "resnet", "resnet_tv", "torchvision_resnet", "resnet34", "tv_resnet34", "resnet50_tv"):
        name = "resnet34"
    if block in ("resnet18",):
        block = "resnet18"
    if block in ("resnet", "resnet_tv", "torchvision_resnet", "resnet34"):
        block = "resnet34"

    if block in ("wrpb", "wdc_net"):
        encoder_cls = WRPBResNetEncoder
    elif name == "resnet18" or block == "resnet18":
        encoder_cls = TVResNet18Encoder
    elif name in ("resnet34",) or block == "resnet34":
        encoder_cls = TVResNet34Encoder
    return build_wdcnet_from_configs(model_cfg, fusion_cfg, encoder_cls=encoder_cls, encoder_cfg=encoder_cfg)


@DATASET_REGISTRY.register("ultrasound_split")
def _build_ultrasound_split(dataset_cfg: Dict, **kwargs: Any):
    from wdcnet.data.datasets import build_split_dataset_from_cfg
    return build_split_dataset_from_cfg(dataset_cfg)


# Some common LR schedulers; optionally used
@SCHEDULER_REGISTRY.register("cosine")
def _cosine_scheduler(optimizer, cfg: Dict):
    import math
    from torch.optim.lr_scheduler import CosineAnnealingLR
    t_max = int(cfg.get("T_max", cfg.get("t_max", cfg.get("epochs", 50))))
    eta_min = float(cfg.get("eta_min", 0.0))
    return CosineAnnealingLR(optimizer, T_max=t_max, eta_min=eta_min)


@SCHEDULER_REGISTRY.register("step")
def _step_scheduler(optimizer, cfg: Dict):
    from torch.optim.lr_scheduler import StepLR
    step_size = int(cfg.get("step_size", 30))
    gamma = float(cfg.get("gamma", 0.1))
    return StepLR(optimizer, step_size=step_size, gamma=gamma)


@SCHEDULER_REGISTRY.register("cosine_warmup")
def _cosine_warmup_scheduler(optimizer, cfg: Dict):
    """Cosine annealing scheduler with linear warmup.

    Config options (all optional, with sensible defaults):
    - T_max / t_max / epochs: total number of epochs (default 50)
    - eta_min: minimum LR multiplier at the end of cosine (default 0.0)
    - warmup_pct: fraction of total epochs to use as linear warmup (default 0.15)

    Returns a LambdaLR that multiplies the optimizer learning rate by a scalar in
    [0,1]. This keeps the scheduler implementation separate from optimizer
    creation (high cohesion) and uses only the passed cfg (low coupling).
    """
    import math
    from torch.optim.lr_scheduler import LambdaLR

    t_max = int(cfg.get("T_max", cfg.get("t_max", cfg.get("epochs", 50))))
    eta_min = float(cfg.get("eta_min", 0.0))
    warmup_pct = float(cfg.get("warmup_pct", cfg.get("warmup", 0.15)))
    warmup_steps = max(0, int(max(0.0, min(1.0, warmup_pct)) * t_max))

    def _lr_lambda(epoch: int) -> float:
        # epoch is 0-based
        if t_max <= 0:
            return 1.0
        # linear warmup: ramp from small positive up to 1.0
        if warmup_steps > 0 and epoch < warmup_steps:
            return float(epoch + 1) / float(max(1, warmup_steps))
        # after warmup: cosine annealing from 1.0 down to eta_min
        progress_epoch = min(epoch, t_max)
        denom = max(1, t_max - warmup_steps)
        progress = float(max(0, progress_epoch - warmup_steps)) / float(denom)
        cosine_factor = eta_min + 0.5 * (1.0 - eta_min) * (1.0 + math.cos(math.pi * progress))
        return float(cosine_factor)

    return LambdaLR(optimizer, lr_lambda=_lr_lambda)
