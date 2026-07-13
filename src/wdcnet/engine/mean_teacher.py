"""Mean Teacher utilities and the paired augmentation training step."""
from __future__ import annotations

from typing import Callable, Tuple, Dict, Optional, Iterator

import torch
from torch import nn, Tensor
from torch.utils.data import DataLoader

from .scheduler import cosine_ema_momentum, linear_warmup_lambda
from .losses.wd_selc import wd_selc_loss, wd_mwir_loss
from .ema import update_ema_model, EMA
from wdcnet.data.transforms.normalize import normalize_raw


# Note: EMA operations are centralized in engine/ema.py; no local EMA updates here.


def paired_augment(
	x: Tensor,
	weak_aug: Callable[[Tensor], Tensor],
	strong_aug: Callable[[Tensor], Tensor],
) -> Tuple[Tensor, Tensor]:
	"""Return (x_teacher_weak, x_student_strong)."""
	x_t = weak_aug(x)
	x_s = strong_aug(x)
	return x_t, x_s

def train_step_mean_teacher(
	student: nn.Module,
	teacher: nn.Module,
	batch_sup: Tuple[Tensor, Tensor],
	device_t: torch.device,
	wd,
	weak_aug: Callable[[Tensor], Tensor],
	strong_aug: Callable[[Tensor], Tensor],
	ce_loss: nn.Module,
	ema_momentum: float,
	consistency_weight: float,
	x_u: Optional[Tensor] = None,
	lambda1: float = 1.0,
	lambda2: float = 1.0,
	temperature: float = 1.0,
	confidence_threshold: float = 0.0,
) -> Tuple[Tensor, float, float]:
	"""Standard Mean Teacher training step with single student forward pass.
	
	Standard Mean Teacher paradigm (two-stream):
	    Stream A (Teacher): x → Weak Aug → Teacher → Soft Target
	    Stream B (Student): x → Strong Aug → Student → Logits (SINGLE OUTPUT)
	    
	    Unified Loss:
	        Loss_Sup = CrossEntropy(Logits, True_Label)
	        Loss_Cons = KL(Logits, Soft_Target)
	        Total_Loss = Loss_Sup + w_cons * Loss_Cons
	
	Key principle: Student model sees ONLY strong augmentation, and this SINGLE output
	               is used for BOTH supervised loss (vs true labels) and consistency loss (vs teacher).
	
	Args:
	    batch_sup: (x_raw_resized, y_label) where x_raw_resized is [B,1,H,W] in [0,1] range
	              Only resized by prepare_batch (NO augmentation/wavelet/normalize yet)
	    x_u: Optional unlabeled data for consistency (if None, uses same batch as supervised)
	    weak_aug: Weak augmentation function (for teacher)
	    strong_aug: Strong augmentation function (for student)
	    consistency_weight: Weight for consistency loss (w_cons)
	    
	Note:
	    - Student does ONE forward pass with strong augmentation
	    - Teacher does ONE forward pass with weak augmentation (no grad)
	    - Both losses use the SAME student logits (no duplicate forward pass)
	    - All augmentation/wavelet/normalize happens in this function (single control point)
	"""
	(x_raw, y_sup) = batch_sup
	
	# Use same batch for consistency if no unlabeled data provided
	if x_u is None:
		x_u = x_raw
	
	# Student forward pass: Strong augmentation (SINGLE OUTPUT for both losses)
	x_student = strong_aug(x_raw)
	
	use_multi = getattr(student, "use_multi_stream", False)
	if use_multi:
		if wd is None:
			raise ValueError("wd (WaveletDecomposition) required for multi-stream model")
		low_s, raw_s, high_s = wd(x_student)
		raw_s_norm = normalize_raw(raw_s, to_minus1_1=True)
		student_inp = {"low": low_s.to(device_t), "raw": raw_s_norm.to(device_t), "high": high_s.to(device_t)}
	else:
		student_inp = normalize_raw(x_student, to_minus1_1=True).to(device_t)
	
	out_s = student(student_inp)
	logits_student = out_s["logits"] if isinstance(out_s, dict) else out_s
	
	# Supervised loss (using SINGLE student output)
	loss_ce = ce_loss(logits_student, y_sup)
	loss = loss_ce
	cons_val = 0.0
	
	# Consistency loss (using SAME student logits, no duplicate forward pass)
	if consistency_weight > 0.0:
		# Teacher forward pass: Weak augmentation (no gradient)
		with torch.no_grad():
			x_teacher = weak_aug(x_u)
			
			if use_multi:
				low_t, raw_t, high_t = wd(x_teacher)
				raw_t_norm = normalize_raw(raw_t, to_minus1_1=True)
				teacher_inp = {"low": low_t.to(device_t), "raw": raw_t_norm.to(device_t), "high": high_t.to(device_t)}
			else:
				teacher_inp = normalize_raw(x_teacher, to_minus1_1=True).to(device_t)
			
			teacher.eval()
			out_t = teacher(teacher_inp)
			logits_teacher = out_t["logits"] if isinstance(out_t, dict) else out_t
		
		# Check if this is WD-SELC mode (head_from_raw_only=True with aux heads)
		is_wd_selc = getattr(student, "head_from_raw_only", False)
		
		if is_wd_selc:
			# Stage 3B: WD-SELC uses auxiliary heads for cross-frequency consistency
			if not isinstance(out_s, dict) or "aux_logits" not in out_s:
				raise ValueError(
					"WD-SELC mode (head_from_raw_only=True) requires aux_logits in model output. "
					"Ensure model is configured with auxiliary heads for low/high streams."
				)
			aux_logits = out_s["aux_logits"]
			student_streams = tuple(getattr(student, "streams", ("low", "raw", "high")))
			
			logits_s_low = aux_logits.get("low") if "low" in student_streams else None
			logits_s_high = aux_logits.get("high") if "high" in student_streams else None
			
			if logits_s_low is None or logits_s_high is None:
				raise ValueError(
					f"WD-SELC requires aux_logits for low/high streams. "
					f"Got aux_logits keys: {list(aux_logits.keys())}, expected: low, high"
				)
			
			# WD-SELC: Cross-frequency consistency (low/high align to teacher's raw output)
			cons = wd_mwir_loss(
				teacher_raw_logits=logits_teacher,
				student_low_logits=logits_s_low,
				student_high_logits=logits_s_high,
				lambda1=float(lambda1),
				lambda2=float(lambda2),
				temperature=float(temperature),
			)
		else:
			# Stage 3A: Standard Mean Teacher KL divergence consistency with FixMatch filtering
			pt = torch.softmax(logits_teacher.detach() / float(temperature), dim=1)
			ls = torch.log_softmax(logits_student / float(temperature), dim=1)
			
			# FixMatch: Only use samples where teacher confidence exceeds threshold
			if confidence_threshold > 0.0:
				max_probs, _ = torch.max(pt, dim=1)
				mask = max_probs >= confidence_threshold
				if mask.sum() > 0:
					cons = -(pt[mask] * ls[mask]).sum(dim=1).mean() * (float(temperature) ** 2)
				else:
					cons = torch.tensor(0.0, device=device_t)
			else:
				cons = -(pt * ls).sum(dim=1).mean() * (float(temperature) ** 2)
		
		loss = loss + consistency_weight * cons
		cons_val = float(cons.item())
	
	return loss, float(loss_ce.item()), cons_val


def run_mean_teacher(
	student: nn.Module,
	teacher: Optional[nn.Module],
	labeled_loader: DataLoader,
	optimizer: torch.optim.Optimizer,
	device: str = "cpu",
	total_epochs: int = 1,
	consistency_warmup_pct: float = 0.15,
	consistency_max_weight: float = 1.0,
	ema_momentum_min: float = 0.99,
	ema_momentum_max: float = 0.999,
	weak_aug: Optional[Callable[[Tensor], Tensor]] = None,
	strong_aug: Optional[Callable[[Tensor], Tensor]] = None,
	ce_loss: Optional[nn.Module] = None,
) -> Dict[str, float]:
	"""Run a minimal Mean Teacher loop for classification.

	- total_steps = len(labeled_loader) * total_epochs
	- EMA momentum follows cosine schedule (m_min -> m_max)
	- consistency weight linearly warms up from 0 to 1 over warmup_pct of total steps

	Returns a dict with simple metrics (train_ce, mean_consistency).
	"""
	device_t = torch.device(device)
	student.to(device_t)
	if teacher is None:
		# initialize teacher via EMA helper to ensure consistent cloning semantics
		teacher = EMA(student, momentum=ema_momentum_max).teacher
	teacher.to(device_t)
	teacher.eval()

	if ce_loss is None:
		ce_loss = nn.CrossEntropyLoss()

	total_steps = max(1, len(labeled_loader) * max(1, total_epochs))
	global_step = 0
	mean_cons = 0.0
	mean_ce = 0.0
	n_batches = 0

	for epoch in range(total_epochs):
		student.train()
		for batch in labeled_loader:
			# supervised batch
			if isinstance(batch, dict):
				x_sup, y_sup = batch["image"].to(device_t), batch["label"].to(device_t)
			else:
				x_sup, y_sup = batch[0].to(device_t), batch[1].to(device_t)

			# 无单独无标注批：此最小示例不计算一致性（或可复用 x_sup 作为来源）
			x_unsup = None

			# EMA momentum and consistency weight schedules
			m = cosine_ema_momentum(global_step, total_steps, m_min=ema_momentum_min, m_max=ema_momentum_max)
			warmup_steps = max(0, int(total_steps * float(consistency_warmup_pct)))
			w_cons = linear_warmup_lambda(global_step, warmup_steps, lambda_max=consistency_max_weight)

			optimizer.zero_grad(set_to_none=True)
			# Prepare labeled batch inputs for step helper
			if isinstance(x_sup, dict):
				batch_sup = ({k: v for k, v in x_sup.items()}, y_sup)
			else:
				batch_sup = (x_sup, y_sup)
			# Run step (computes losses, no optimizer/EMA inside)
			loss, loss_ce_val, cons_val = train_step_mean_teacher(
				student=student,
				teacher=teacher,
				batch_sup=batch_sup,
				device_t=device_t,
				wd=None,  # Minimal example: not using WD here; pipeline variant will pass wd
				weak_aug=weak_aug or (lambda t: t),
				strong_aug=strong_aug or (lambda t: t),
				ce_loss=ce_loss,
				ema_momentum=m,
				consistency_weight=w_cons,
				x_u=x_unsup,
			)
			loss.backward()
			optimizer.step()
			# EMA update after student step
			update_ema_model(teacher, student, m)

			mean_ce += float(loss_ce_val)
			mean_cons += float(cons_val)
			n_batches += 1
			global_step += 1

	return {
		"train_ce": mean_ce / max(1, n_batches),
		"mean_consistency": (mean_cons / max(1, n_batches)),
	}


def copy_model(model: nn.Module) -> nn.Module:
	"""Deprecated: use EMA(model).teacher instead (kept for compatibility in legacy code)."""
	return EMA(model).teacher
