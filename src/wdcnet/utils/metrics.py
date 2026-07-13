"""Classification metrics utilities (decoupled and reusable).

Provides light-weight functions to compute accuracy and F1 (binary or macro),
optionally confusion matrix. Designed to work with torch Tensors but returns
plain Python floats for easy logging/CSV export.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Literal, Optional, Tuple

import torch
from torch import Tensor


def _to_labels(preds_or_logits: Tensor) -> Tensor:
	"""Convert logits/probs to hard labels along dim=1 if 2D, else return as is.

	Supports shapes:
	- [B, C] -> argmax
	- [B] (already labels) -> returned unchanged
	"""
	if preds_or_logits.dim() == 2:
		return preds_or_logits.argmax(dim=1)
	if preds_or_logits.dim() == 1:
		return preds_or_logits
	raise ValueError(f"Unsupported tensor shape for labels: {tuple(preds_or_logits.shape)}")


def accuracy(preds_or_logits: Tensor, targets: Tensor) -> float:
	preds = _to_labels(preds_or_logits)
	return (preds == targets).float().mean().item()


def f1_score(
	preds_or_logits: Tensor,
	targets: Tensor,
	average: Literal["binary", "macro"] = "binary",
	num_classes: Optional[int] = None,
) -> float:
	"""Compute F1 score.

	- binary: positive class is max label (1) if labels in {0,1}. If more than 2 classes, falls back to macro.
	- macro: unweighted mean of per-class F1.
	
	Args:
		num_classes: Total number of classes in dataset. If None, inferred from batch 
					 (CAUTION: may be incorrect if batch doesn't contain all classes).
	"""
	preds = _to_labels(preds_or_logits)
	if num_classes is None:
		# Fallback: infer from current batch (may be wrong!)
		num_classes = int(max(int(preds.max().item()), int(targets.max().item())) + 1)
	if num_classes <= 1:
		return 0.0
	if average == "binary" and num_classes == 2:
		pos = 1
		tp = ((preds == pos) & (targets == pos)).sum().item()
		fp = ((preds == pos) & (targets != pos)).sum().item()
		fn = ((preds != pos) & (targets == pos)).sum().item()
		precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
		recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
		if precision + recall == 0:
			return 0.0
		return 2 * precision * recall / (precision + recall)

	# macro
	f1s = []
	for c in range(num_classes):
		tp = ((preds == c) & (targets == c)).sum().item()
		fp = ((preds == c) & (targets != c)).sum().item()
		fn = ((preds != c) & (targets == c)).sum().item()
		prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
		rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
		f1 = 0.0 if (prec + rec) == 0 else 2 * prec * rec / (prec + rec)
		f1s.append(f1)
	return float(sum(f1s) / max(1, len(f1s)))


def confusion_matrix(preds_or_logits: Tensor, targets: Tensor, num_classes: Optional[int] = None) -> Tensor:
	preds = _to_labels(preds_or_logits)
	if num_classes is None:
		num_classes = int(max(int(preds.max().item()), int(targets.max().item())) + 1)
	cm = torch.zeros((num_classes, num_classes), dtype=torch.long)
	for p, t in zip(preds.view(-1), targets.view(-1)):
		cm[int(t.item()), int(p.item())] += 1
	return cm


def classification_report(
	preds_or_logits: Tensor,
	targets: Tensor,
	f1_average: Literal["binary", "macro"] = "binary",
	num_classes: Optional[int] = None,
) -> Dict[str, float]:
	"""Return a dict with Accuracy and F1 according to requested average.
	
	Args:
		num_classes: Total number of classes in dataset (recommended to avoid F1=0 bugs).
	"""
	return {
		"acc": accuracy(preds_or_logits, targets),
		"f1": f1_score(preds_or_logits, targets, average=f1_average, num_classes=num_classes),
	}


@dataclass
class RunningMeter:
	total: float = 0.0
	count: int = 0

	def update(self, value: float, n: int = 1) -> None:
		self.total += float(value) * n
		self.count += int(n)

	@property
	def avg(self) -> float:
		return self.total / self.count if self.count > 0 else 0.0
