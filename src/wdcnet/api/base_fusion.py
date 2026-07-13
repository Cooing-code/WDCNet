"""Base fusion interface for pyramid/cross-attention fusion across streams."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict

from torch import Tensor, nn


StageFeatures = Dict[str, Tensor]


class BaseFusion(nn.Module, ABC):
	"""Fuse multi-stage features from multiple streams into one dict."""

	@abstractmethod
	def forward(
		self,
		feats_low: StageFeatures | None,
		feats_raw: StageFeatures | None,
		feats_high: StageFeatures | None,
	) -> StageFeatures:  # pragma: no cover - interface
		raise NotImplementedError
