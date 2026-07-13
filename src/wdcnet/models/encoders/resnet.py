"""Minimal ResNet-like encoder returning multi-stage feature dict.

This is a light implementation to avoid extra dependencies while providing
stable multi-stage outputs compatible with the BaseEncoder contract.
It is NOT an exact torchvision ResNet; it's a pragmatic minimal variant.
"""
from __future__ import annotations

from typing import Dict, List

import torch
from torch import Tensor, nn

from ...api.base_encoder import BaseEncoder, StageFeatures


def conv3x3(in_ch: int, out_ch: int, stride: int = 1) -> nn.Conv2d:
	return nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)


class BasicBlock(nn.Module):
	expansion = 1

	def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
		super().__init__()
		self.conv1 = conv3x3(in_ch, out_ch, stride)
		self.bn1 = nn.GroupNorm(num_groups=min(32, out_ch), num_channels=out_ch)
		self.relu = nn.ReLU(inplace=True)
		self.conv2 = conv3x3(out_ch, out_ch)
		self.bn2 = nn.GroupNorm(num_groups=min(32, out_ch), num_channels=out_ch)

		self.downsample = None
		if stride != 1 or in_ch != out_ch:
			self.downsample = nn.Sequential(
				nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
				nn.GroupNorm(num_groups=min(32, out_ch), num_channels=out_ch),
			)

	def forward(self, x: Tensor) -> Tensor:
		identity = x
		out = self.conv1(x)
		out = self.bn1(out)
		out = self.relu(out)
		out = self.conv2(out)
		out = self.bn2(out)
		if self.downsample is not None:
			identity = self.downsample(x)
		out = out + identity
		out = self.relu(out)
		return out


class BasicResNetEncoder(BaseEncoder):
	"""A simple 4-stage encoder with downsampling at each stage except stage1.

	Args:
		in_channels: input channels (default 1 for grayscale)
		channels: channels per stage (len=4). Default [64,128,256,512]
		blocks: number of blocks per stage. Default [2,2,2,2]
	"""

	def __init__(
		self,
		in_channels: int = 1,
		channels: List[int] | None = None,
		blocks: List[int] | None = None,
	) -> None:
		super().__init__()
		channels = channels or [64, 128, 256, 512]
		blocks = blocks or [2, 2, 2, 2]

		# Expose per-stage output channels for downstream heads
		self.out_channels_map = {
			"stage1": int(channels[0]),
			"stage2": int(channels[1]),
			"stage3": int(channels[2]),
			"stage4": int(channels[3]),
		}

		assert len(channels) == 4 and len(blocks) == 4

		self.stem = nn.Sequential(
			nn.Conv2d(in_channels, channels[0], kernel_size=3, stride=1, padding=1, bias=False),
			nn.GroupNorm(num_groups=min(32, channels[0]), num_channels=channels[0]),
			nn.ReLU(inplace=True),
		)

		self.layer1 = self._make_layer(channels[0], channels[0], blocks[0], stride=1)
		self.layer2 = self._make_layer(channels[0], channels[1], blocks[1], stride=2)
		self.layer3 = self._make_layer(channels[1], channels[2], blocks[2], stride=2)
		self.layer4 = self._make_layer(channels[2], channels[3], blocks[3], stride=2)

	def _make_layer(self, in_ch: int, out_ch: int, num_blocks: int, stride: int) -> nn.Sequential:
		layers = [BasicBlock(in_ch, out_ch, stride=stride)]
		for _ in range(1, num_blocks):
			layers.append(BasicBlock(out_ch, out_ch, stride=1))
		return nn.Sequential(*layers)

	def forward(self, x: Tensor) -> StageFeatures:
		feats: StageFeatures = {}
		x = self.stem(x)  # keep resolution
		x = self.layer1(x)
		feats["stage1"] = x
		x = self.layer2(x)
		feats["stage2"] = x
		x = self.layer3(x)
		feats["stage3"] = x
		x = self.layer4(x)
		feats["stage4"] = x
		return feats
