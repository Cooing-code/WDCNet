"""Supervised loss utilities.

Provides a thin wrapper around CrossEntropyLoss with optional label smoothing,
so training loops can share a single entry-point and swap implementations if needed.
"""
from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor, nn


def supervised_loss(
	logits: Tensor,
	target: Tensor,
	label_smoothing: float = 0.0,
	ignore_index: int = -100,
) -> Tensor:
	"""Compute supervised classification loss.

	Args:
		logits: [B, C] unnormalized scores.
		target: [B] class indices.
		label_smoothing: smoothing factor in [0, 1). When 0, reduces to standard CE.
		ignore_index: optional ignore index for CE.

	Returns:
		scalar loss tensor.
	"""
	ls = float(label_smoothing)
	if ls <= 0.0:
		ce = nn.CrossEntropyLoss(ignore_index=ignore_index)
		return ce(logits, target)
	# manual label smoothing cross-entropy
	# Convert targets to smoothed one-hot distributions
	# Standard formula: smooth_label = (1 - α) * one_hot + α / C
	with torch.no_grad():
		B, C = logits.shape
		smooth_pos = 1.0 - ls + ls / C  # = 1 - α + α/C = 1 - α(C-1)/C
		smooth_neg = ls / C  # uniform distribution of α over all classes
		target_onehot = torch.full_like(logits, fill_value=smooth_neg)
		target_onehot.scatter_(1, target.view(-1, 1), smooth_pos)
		target_onehot[target == ignore_index] = 0.0
	log_prob = torch.log_softmax(logits, dim=1)
	loss = -(target_onehot * log_prob).sum(dim=1)
	if ignore_index >= 0:
		mask = (target != ignore_index).float()
		loss = (loss * mask).sum() / mask.clamp_min(1.0).sum()
	else:
		loss = loss.mean()
	return loss
