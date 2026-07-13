"""Base model interface for WDC-Net variants."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict

from torch import Tensor, nn


class BaseModel(nn.Module, ABC):
	"""All models should implement a forward returning outputs dict.

	Expected:
	- inputs: dict with keys like {'low':T, 'raw':T, 'high':T} or a single Tensor
	- returns: {'logits': Tensor[B, num_classes], 'feats': optional dict}
	"""

	@abstractmethod
	def forward(self, inputs: Dict[str, Tensor] | Tensor) -> Dict[str, Tensor]:  # pragma: no cover - interface
		raise NotImplementedError
