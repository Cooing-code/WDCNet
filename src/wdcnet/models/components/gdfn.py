"""Gated Depthwise-Feedforward Network (GDFN).

Implements the gating formula described in the spec:
  - project_in: pointwise conv to expand channels (producing 2*hidden)
  - depthwise conv
  - chunk along channels -> x1, x2
  - gate: GELU(x1) * x2
  - project_out: pointwise conv to original channels

Optionally applies dropout. No normalization inside; leave it to caller/module.
"""
from __future__ import annotations

from typing import Optional

import torch
from torch import nn, Tensor


class GDFN(nn.Module):
	def __init__(
		self,
		channels: int,
		expansion: float = 2.66,
		kernel_size: int = 3,
		dropout: float = 0.1,
	) -> None:
		super().__init__()
		hidden = max(1, int(channels * expansion))
		padding = kernel_size // 2
		self.project_in = nn.Conv2d(channels, hidden * 2, kernel_size=1)
		self.dwconv = nn.Conv2d(hidden * 2, hidden * 2, kernel_size=kernel_size, stride=1,
								 padding=padding, groups=hidden * 2)
		self.project_out = nn.Conv2d(hidden, channels, kernel_size=1)
		self.dropout = nn.Dropout(p=dropout) if dropout and dropout > 0 else nn.Identity()
		self.act = nn.GELU()

	def forward(self, x: Tensor) -> Tensor:
		g = self.project_in(x)
		g = self.dwconv(g)
		x1, x2 = g.chunk(2, dim=1)
		g = self.act(x1) * x2
		g = self.project_out(g)
		g = self.dropout(g)
		return g
