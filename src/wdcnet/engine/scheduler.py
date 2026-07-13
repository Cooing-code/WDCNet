"""Schedulers for EMA momentum and loss weights.

- cosine_ema_momentum: momentum(t) increases smoothly from m_min to m_max
- linear_warmup_lambda: legacy epoch-based warmup (kept for compatibility)
- linear_warmup_by_pct: step-based warmup using percentage of total steps (preferred)
"""
from __future__ import annotations

import math


def cosine_ema_momentum(step: int, total_steps: int, m_min: float = 0.99, m_max: float = 0.999) -> float:
	"""Cosine schedule from m_min to m_max over total_steps.

	Args:
		step: current global step (0-based)
		total_steps: total training steps
		m_min: starting momentum (e.g., 0.99)
		m_max: ending momentum (e.g., 0.999)
	"""
	if total_steps <= 0:
		return m_max
	cos_val = (1 - math.cos(math.pi * min(step, total_steps) / total_steps)) / 2.0
	return m_min + (m_max - m_min) * cos_val


def linear_warmup_lambda(epoch: int, warmup_epochs: int, lambda_max: float = 1.0) -> float:
	"""Linear warmup from 0 to lambda_max over warmup_epochs.

	After warmup, returns lambda_max.
	"""
	if warmup_epochs <= 0:
		return lambda_max
	ratio = min(max(epoch, 0), warmup_epochs) / float(warmup_epochs)
	return lambda_max * ratio


def linear_warmup_by_pct(
	current_step: int,
	total_steps: int,
	warmup_pct: float = 0.15,
	lambda_max: float = 1.0,
) -> float:
	"""Linear warmup by percentage of total steps.

	Args:
		current_step: 0-based global step.
		total_steps: total number of training steps (= len(train_loader) * total_epochs).
		warmup_pct: warmup duration as a fraction in [0,1], default 0.15.
		lambda_max: maximum value after warmup (default 1.0).

	Returns:
		A scalar in [0, lambda_max], increasing linearly from 0 to lambda_max
		within the warmup region, then clamped at lambda_max.
	"""
	if total_steps <= 0:
		return lambda_max
	warmup_steps = max(1, int(total_steps * max(0.0, min(1.0, warmup_pct))))
	ratio = min(max(current_step, 0), warmup_steps) / float(warmup_steps)
	return lambda_max * ratio