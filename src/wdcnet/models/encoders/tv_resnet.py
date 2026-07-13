"""Torchvision ResNet encoders returning stage1..4 feature maps."""
from __future__ import annotations

from torch import nn, Tensor

from ...api.base_encoder import BaseEncoder, StageFeatures


class _TVResNetEncoder(BaseEncoder):
    def __init__(self, variant: str, in_channels: int = 1, maxpool_stride: int = 2) -> None:
        super().__init__()
        try:
            import torchvision.models as tvm
        except Exception as e:  # pragma: no cover - environment dependent
            raise ImportError("torchvision is required for torchvision-based ResNet encoders") from e

        builders = {
            "resnet18": tvm.resnet18,
            "resnet34": tvm.resnet34,
        }
        if variant not in builders:
            raise ValueError(f"Unsupported torchvision ResNet variant: {variant}")

        backbone = builders[variant](weights=None)

        if in_channels != 3:
            old_conv1: nn.Conv2d = backbone.conv1
            new_conv1 = nn.Conv2d(
                in_channels,
                old_conv1.out_channels,
                kernel_size=old_conv1.kernel_size,
                stride=old_conv1.stride,
                padding=old_conv1.padding,
                bias=False,
            )
            backbone.conv1 = new_conv1

        backbone.maxpool = nn.MaxPool2d(kernel_size=3, stride=maxpool_stride, padding=1)
        self._replace_batchnorm_with_groupnorm(backbone)

        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool)
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4
        self.out_channels_map = {"stage1": 64, "stage2": 128, "stage3": 256, "stage4": 512}

    def _replace_batchnorm_with_groupnorm(self, module: nn.Module) -> None:
        for name, child in module.named_children():
            if isinstance(child, nn.BatchNorm2d):
                num_channels = child.num_features
                setattr(module, name, nn.GroupNorm(num_groups=min(32, num_channels), num_channels=num_channels))
            else:
                self._replace_batchnorm_with_groupnorm(child)

    def forward(self, x: Tensor) -> StageFeatures:  # type: ignore[override]
        x = self.stem(x)
        s1 = self.layer1(x)
        s2 = self.layer2(s1)
        s3 = self.layer3(s2)
        s4 = self.layer4(s3)
        return {"stage1": s1, "stage2": s2, "stage3": s3, "stage4": s4}


class TVResNet18Encoder(_TVResNetEncoder):
    def __init__(self, in_channels: int = 1, maxpool_stride: int = 2) -> None:
        super().__init__("resnet18", in_channels=in_channels, maxpool_stride=maxpool_stride)


class TVResNet34Encoder(_TVResNetEncoder):
    def __init__(self, in_channels: int = 1, maxpool_stride: int = 2) -> None:
        super().__init__("resnet34", in_channels=in_channels, maxpool_stride=maxpool_stride)
