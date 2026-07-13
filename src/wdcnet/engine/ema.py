"""EMA utilities for teacher parameter updates.

Provides a simple function to update a teacher model with Exponential Moving
Average (EMA) of a student model's parameters and buffers, as commonly used in
Mean Teacher and related semi-supervised methods.
"""
from __future__ import annotations

from typing import Iterable

import torch
from torch import nn


@torch.no_grad()
def update_ema_model(teacher: nn.Module, student: nn.Module, momentum: float) -> None:
	"""EMA update: teacher = m * teacher + (1 - m) * student.

	Args:
		teacher: The teacher model to be updated in-place (no grad).
		student: The student model providing the new parameters.
		momentum: EMA momentum 'm' in [0,1). Larger means slower updates.
	"""
	m = float(momentum)
	
	# Verify parameter count matches
	teacher_params = list(teacher.parameters())
	student_params = list(student.parameters())
	if len(teacher_params) != len(student_params):
		raise RuntimeError(
			f"Teacher and student parameter count mismatch: "
			f"teacher has {len(teacher_params)} parameters, student has {len(student_params)}. "
			f"This indicates the models have different architectures."
		)
	
	for idx, (t_param, s_param) in enumerate(zip(teacher_params, student_params)):
		if t_param.shape != s_param.shape:
			raise RuntimeError(
				f"Parameter shape mismatch at index {idx}: "
				f"teacher shape {t_param.shape}, student shape {s_param.shape}. "
				f"Ensure teacher is a proper deepcopy of student with identical architecture."
			)
		t_param.data.mul_(m).add_(s_param.data, alpha=1.0 - m)
	
	# sync buffers (e.g., BatchNorm running stats) with EMA
	for t_buf, s_buf in zip(teacher.buffers(), student.buffers()):
		t_buf.data.copy_(t_buf.data * m + s_buf.data * (1.0 - m))


class EMA:
	"""Lightweight EMA helper that maintains a shadow (teacher) of a model.

	Example:
		ema = EMA(student, momentum=0.99)
		... each step ...
		ema.update(student)
		teacher = ema.teacher
	"""

	def __init__(self, model: nn.Module, momentum: float = 0.99) -> None:
		self.teacher = self._clone_model(model)
		self.momentum = float(momentum)
		for p in self.teacher.parameters():
			p.requires_grad_(False)
		self.teacher.eval()

	@staticmethod
	def _clone_model(model: nn.Module) -> nn.Module:
		import copy
		return copy.deepcopy(model)

	@torch.no_grad()
	def update(self, model: nn.Module) -> None:
		update_ema_model(self.teacher, model, self.momentum)