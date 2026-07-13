"""
Abstract encoder interface for WDC-Net.

Contract:
- Input: Tensor [B, C, H, W]
- Output: Dict[str, Tensor] with keys like {'stage1', 'stage2', 'stage3', 'stage4'}
	Each stage is a feature map with progressively reduced spatial resolution.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict

import torch
from torch import Tensor, nn


StageFeatures = Dict[str, Tensor]


class BaseEncoder(nn.Module, ABC):
		"""Encoder base class returning multi-stage feature dict."""

		@abstractmethod
		def forward(self, x: Tensor) -> StageFeatures:  # pragma: no cover - interface
				raise NotImplementedError

