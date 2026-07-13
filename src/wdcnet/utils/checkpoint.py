"""Checkpoint utilities for saving/loading and best-model tracking."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, Optional

import torch


def save_checkpoint(state: Dict[str, Any], path: str) -> None:
	os.makedirs(os.path.dirname(path), exist_ok=True)
	torch.save(state, path)


def load_checkpoint(path: str, map_location: Optional[str] = None) -> Dict[str, Any]:
	return torch.load(path, map_location=map_location or "cpu")


@dataclass
class BestModelTracker:
	metric_name: str = "val_acc"
	maximize: bool = True
	best_value: Optional[float] = None
	best_path: Optional[str] = None
	best_epoch: Optional[int] = None

	def is_better(self, value: float) -> bool:
		if self.best_value is None:
			return True
		return (value > self.best_value) if self.maximize else (value < self.best_value)

	def update(self, value: float, model: torch.nn.Module, path: str, extra: Optional[Dict[str, Any]] = None) -> bool:
		"""Save new best model if improved. Returns True if updated."""
		if self.is_better(value):
			state = {
				"model_state": model.state_dict(),
				"metric": self.metric_name,
				"metric_value": float(value),
			}
			if extra:
				state.update(extra)
			save_checkpoint(state, path)
			self.best_value = float(value)
			self.best_path = path
			# Extract epoch from extra if provided
			if extra and "epoch" in extra:
				self.best_epoch = int(extra["epoch"])
			return True
		return False
