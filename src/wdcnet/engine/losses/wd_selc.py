"""Wavelet-decoupled self-ensembling consistency losses."""
from __future__ import annotations

from typing import Literal

import torch
from torch import Tensor
import torch.nn.functional as F


def wd_selc_loss(
	student_low_logits: Tensor,
	teacher_raw_logits: Tensor,
	temperature: float = 1.0,
	reduction: Literal["batchmean", "mean", "sum"] = "batchmean",
) -> Tensor:
	"""Compute KL(p_teacher||p_student) with teacher detached.

	Args:
		student_low_logits: [B,C] or [B,C,H,W]
		teacher_raw_logits: same shape as student logits
		temperature: optional temperature scaling
		reduction: kl_div reduction mode
	"""
	# Align shapes and compute softmax after temperature scaling
	s = student_low_logits / temperature
	t = teacher_raw_logits.detach() / temperature

	logps = F.log_softmax(s, dim=1 if s.dim() == 2 else 1)
	pt = F.softmax(t, dim=1 if t.dim() == 2 else 1)

	loss = F.kl_div(logps, pt, reduction=reduction)
	# Optionally scale by T^2 as in knowledge distillation
	if temperature != 1.0:
		loss = loss * (temperature * temperature)
	return loss


def wd_mwir_loss(
	teacher_raw_logits: Tensor,
	student_low_logits: Tensor | None = None,
	student_high_logits: Tensor | None = None,
	lambda1: float = 1.0,
	lambda2: float = 1.0,
	temperature: float = 1.0,
	reduction: Literal["batchmean", "mean", "sum"] = "batchmean",
) -> Tensor:
	"""Multi-way Independent Regularization (MWIR).

	L = lambda1 * KL(p_t_raw || p_s_low) + lambda2 * KL(p_t_raw || p_s_high)

	Any missing student branch (low/high) is treated as zero contribution.
	"""
	total = torch.zeros((), device=teacher_raw_logits.device, dtype=teacher_raw_logits.dtype)
	if student_low_logits is not None:
		total = total + lambda1 * wd_selc_loss(student_low_logits, teacher_raw_logits, temperature=temperature, reduction=reduction)
	if student_high_logits is not None:
		total = total + lambda2 * wd_selc_loss(student_high_logits, teacher_raw_logits, temperature=temperature, reduction=reduction)
	return total
