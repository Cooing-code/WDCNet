"""Wavelet Residual Pyramid Block (WRPB)."""
from __future__ import annotations

from typing import Optional

import torch
from torch import nn, Tensor

from .mwpt import MWPT


class DropPath(nn.Module):
	"""Stochastic Depth/DropPath per sample (when applied in main path).

	Reference: https://arxiv.org/abs/1603.09382
	"""

	def __init__(self, drop_prob: float = 0.0) -> None:
		super().__init__()
		self.drop_prob = float(drop_prob)

	def forward(self, x: Tensor) -> Tensor:  # type: ignore[override]
		if self.drop_prob == 0.0 or not self.training:
			return x
		keep_prob = 1.0 - self.drop_prob
		# shape for broadcasting: (B, 1, 1, 1)
		shape = (x.shape[0],) + (1,) * (x.ndim - 1)
		random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
		random_tensor.floor_()
		return x.div(keep_prob) * random_tensor


class SqueezeExcitation(nn.Module):
	def __init__(self, channels: int, reduction: int = 16) -> None:
		super().__init__()
		hidden = max(1, channels // reduction)
		self.pool = nn.AdaptiveAvgPool2d(1)
		self.fc1 = nn.Conv2d(channels, hidden, kernel_size=1)
		self.act = nn.ReLU(inplace=True)
		self.fc2 = nn.Conv2d(hidden, channels, kernel_size=1)
		self.gate = nn.Sigmoid()

	def forward(self, x: Tensor) -> Tensor:  # type: ignore[override]
		w = self.pool(x)
		w = self.fc1(w)
		w = self.act(w)
		w = self.fc2(w)
		w = self.gate(w)
		return x * w


def conv3x3(in_ch: int, out_ch: int, stride: int = 1) -> nn.Conv2d:
	return nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)


class WRPB(nn.Module):
	def __init__(
		self,
		in_channels: int,
		out_channels: int,
		stride: int = 1,
		expansion: int = 4,
		mwpt_kwargs: Optional[dict] = None,
		droppath_p: float = 0.0,
		use_se: bool = True,
		se_reduction: int = 16,
	) -> None:
		"""WRPB compatible with ResNet Bottleneck API.

		Args:
			in_channels: input channels
			out_channels: output channels of the block (after expansion)
			stride: stride for downsampling
			expansion: bottleneck expansion (default 4 like ResNet)
			mwpt_kwargs: extra args passed to MWPT
		"""
		super().__init__()
		mwpt_kwargs = mwpt_kwargs or {}
		mid_channels = out_channels // expansion

		# 1x1 reduce
		self.conv_reduce = nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False)
		self.bn_reduce = nn.GroupNorm(num_groups=min(32, mid_channels), num_channels=mid_channels)
		self.relu = nn.ReLU(inplace=True)

		# Parallel branches
		self.conv3 = conv3x3(mid_channels, mid_channels, stride=stride)
		self.bn3 = nn.GroupNorm(num_groups=min(32, mid_channels), num_channels=mid_channels)

		self.mwpt = MWPT(mid_channels, **mwpt_kwargs)
		self.drop_path = DropPath(droppath_p) if droppath_p and droppath_p > 0 else nn.Identity()
		# Use ceil_mode to better match Conv(stride=2, padding=1) output shape on odd sizes
		self.pool_down = nn.AvgPool2d(kernel_size=stride, stride=stride, ceil_mode=True) if stride > 1 else nn.Identity()

		# Optional SE after branch fusion (on concatenated features)
		self.use_se = use_se
		self.se = SqueezeExcitation(mid_channels * 2, reduction=se_reduction) if use_se else nn.Identity()

		# Fuse concat(mid, mid) [after SE] -> out_channels
		self.conv_fuse = nn.Conv2d(mid_channels * 2, out_channels, kernel_size=1, bias=False)
		self.bn_fuse = nn.GroupNorm(num_groups=min(32, out_channels), num_channels=out_channels)

		# Residual downsample if shape mismatch
		self.downsample = None
		if stride != 1 or in_channels != out_channels:
			self.downsample = nn.Sequential(
				nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
				nn.GroupNorm(num_groups=min(32, out_channels), num_channels=out_channels),
			)

	def forward(self, x: Tensor) -> Tensor:
		identity = x

		y = self.conv_reduce(x)
		y = self.bn_reduce(y)
		y = self.relu(y)

		# Conv path
		a = self.conv3(y)
		a = self.bn3(a)

		# MWPT path, apply pooling for stride>1 to align spatial size
		b_in = self.pool_down(y)
		b = self.mwpt(b_in)
		b = self.drop_path(b)

		z = torch.cat([a, b], dim=1)
		z = self.se(z)
		z = self.conv_fuse(z)
		z = self.bn_fuse(z)

		if self.downsample is not None:
			identity = self.downsample(x)

		z = z + identity
		z = self.relu(z)
		return z
