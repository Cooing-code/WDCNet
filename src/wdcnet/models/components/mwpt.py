"""Multi-scale Wavelet Pooling Transformer (MWPT)."""
from __future__ import annotations

from typing import Iterable

import torch
from torch import nn, Tensor

from .mwpa import MWPA
from .gdfn import GDFN


class MWPT(nn.Module):
	def __init__(
		self,
		channels: int,
		pool_kernels: Iterable[int] = (3, 5, 7),
		wave: str = "haar",
		gdfn_expansion: float = 2.66,
		gdfn_dropout: float = 0.1,
	) -> None:
		super().__init__()
		# Enforce wavelet path inside MWPA
		self.mwpa = MWPA(channels, pool_kernels=pool_kernels, use_wavelet=True, wave=wave)
		self.gdfn = GDFN(channels, expansion=gdfn_expansion, dropout=gdfn_dropout)
		self.bn = nn.BatchNorm2d(channels)

	def forward(self, x: Tensor) -> Tensor:
		att = self.mwpa(x)
		g = self.gdfn(att)
		y = self.bn(x + g)
		return y
