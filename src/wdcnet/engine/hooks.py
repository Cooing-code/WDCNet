"""Training/Evaluation hooks: logging, evaluation, early stopping, etc.

Minimal hook system to keep training loops clean while enabling pluggable
behaviors. Hooks are optional and can be provided from the pipeline.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional


class Hook:
	"""Base Hook with no-ops for common lifecycle events."""

	def on_epoch_end(self, epoch: int, logs: Dict[str, float]) -> None:  # pragma: no cover - trivial
		pass

	def on_validation_end(self, epoch: int, logs: Dict[str, float]) -> None:  # pragma: no cover - trivial
		pass

	def on_train_end(self, logs: Optional[Dict[str, float]] = None) -> None:  # pragma: no cover - trivial
		pass


class LoggingHook(Hook):
	"""Simple console logger hook."""

	def __init__(self, prefix: str = "") -> None:
		self.prefix = prefix

	def on_epoch_end(self, epoch: int, logs: Dict[str, float]) -> None:
		msg = ", ".join([f"{k}={v:.4f}" for k, v in logs.items()])
		print(f"{self.prefix}epoch={epoch}: {msg}")

	def on_validation_end(self, epoch: int, logs: Dict[str, float]) -> None:
		msg = ", ".join([f"{k}={v:.4f}" for k, v in logs.items()])
		print(f"{self.prefix}val@{epoch}: {msg}")


class EarlyStoppingException(RuntimeError):
	pass


@dataclass
class EarlyStoppingHook(Hook):
	"""Early stopping based on a monitored metric (e.g., val_acc or val_f1).

	Args:
		monitor: key in logs dict to monitor.
		patience: epochs to wait for improvement before stopping.
		mode: 'max' or 'min'.
	"""

	monitor: str = "val_acc"
	patience: int = 10
	mode: str = "max"

	def __post_init__(self) -> None:
		self.best = None
		self.bad_epochs = 0

	def on_validation_end(self, epoch: int, logs: Dict[str, float]) -> None:
		val = logs.get(self.monitor)
		if val is None:
			return
		if self.best is None:
			self.best = val
			self.bad_epochs = 0
			return
		improved = val > self.best if self.mode == "max" else val < self.best
		if improved:
			self.best = val
			self.bad_epochs = 0
		else:
			self.bad_epochs += 1
			if self.bad_epochs >= self.patience:
				raise EarlyStoppingException(f"Early stopping at epoch {epoch}: no improvement on {self.monitor}")