"""Evaluation utilities: compute metrics on a dataloader and save CSV.

This module is imported by training scripts. It keeps evaluation decoupled
from training loops.
"""
from __future__ import annotations

import csv
import os
from typing import Callable, Dict, Iterable, Optional

import torch
from torch import nn, Tensor
from torch.utils.data import DataLoader

from wdcnet.utils.metrics import classification_report, RunningMeter
from sklearn.metrics import roc_auc_score, average_precision_score


def evaluate_model(
	model: nn.Module,
	loader: DataLoader,
	device: str = "cpu",
	f1_average: str = "macro",
	prepare_batch: Optional[Callable[[dict], tuple[dict | Tensor, Tensor]]] = None,
	compute_auc: bool = False,
	compute_loss: bool = False,
	loss_fn: Optional[Callable[[Tensor, Tensor], Tensor]] = None,
) -> Dict[str, float]:
	"""Run evaluation and return metrics.

	Args:
	  prepare_batch: callable that maps dataset sample to (model_inputs, targets)
					  where model_inputs is either Tensor or dict of Tensors.
	  compute_loss: if True, compute and return average loss
	  loss_fn: loss function, defaults to CrossEntropyLoss if not provided
	"""
	device_t = torch.device(device)
	model.eval()
	mets = {"acc": RunningMeter(), "f1": RunningMeter()}
	all_logits: list[Tensor] = []
	all_targets: list[Tensor] = []
	if compute_loss:
		mets["loss"] = RunningMeter()
		if loss_fn is None:
			from wdcnet.engine.losses.supervised import supervised_loss
			loss_fn = lambda logits, target: supervised_loss(logits, target)
	with torch.no_grad():
		for batch in loader:
			if prepare_batch is not None:
				x, y = prepare_batch(batch)
			else:
				if isinstance(batch, dict):
					x, y = batch["image"], batch["label"]
				else:
					x, y = batch
			if isinstance(x, dict):
				x = {k: v.to(device_t) for k, v in x.items()}
			else:
				x = x.to(device_t)
			y = y.to(device_t)
			out = model(x)
			logits = out["logits"] if isinstance(out, dict) else out
			if compute_auc:
				all_logits.append(logits.detach().cpu())
				all_targets.append(y.detach().cpu())
			# Infer num_classes from model output to avoid F1=0 bug when batch has single class
			num_classes = logits.size(1) if logits.dim() == 2 else None
			rep = classification_report(logits, y, f1_average=f1_average, num_classes=num_classes)  # type: ignore[arg-type]
			n = int(y.numel())
			mets["acc"].update(rep["acc"], n)
			mets["f1"].update(rep["f1"], n)
			if compute_loss:
				loss = loss_fn(logits, y)
				mets["loss"].update(float(loss.item()), n)
	# Aggregate metrics
	out = {"acc": mets["acc"].avg, "f1": mets["f1"].avg}
	if compute_loss and "loss" in mets:
		out["loss"] = mets["loss"].avg
	if compute_auc:
		# Global AUC computation (fail-fast on single-class dataset)
		if len(all_logits) == 0:
			out["roc_auc"], out["pr_auc"] = float("nan"), float("nan")
		else:
			logits_cat = torch.cat(all_logits, dim=0)
			targets_cat = torch.cat(all_targets, dim=0)
			if logits_cat.dim() != 2 or logits_cat.size(1) < 2:
				out["roc_auc"], out["pr_auc"] = float("nan"), float("nan")
			else:
				classes_present = set(map(int, set(targets_cat.tolist())))
				if len(classes_present) < 2:
					# Entire eval set single-class: metrics undefined; raise informative warning via print
					print("[evaluate_model] WARNING: Entire evaluation set contains a single class; ROC/PR AUC undefined.")
					out["roc_auc"], out["pr_auc"] = float("nan"), float("nan")
				else:
					probs = torch.softmax(logits_cat, dim=1).cpu().numpy()
					y_true = targets_cat.cpu().numpy()
					try:
						if probs.shape[1] == 2:
							p1 = probs[:, 1]
							out["roc_auc"] = float(roc_auc_score(y_true, p1))
							out["pr_auc"] = float(average_precision_score(y_true, p1))
						else:
							out["roc_auc"] = float(roc_auc_score(y_true, probs, multi_class="ovr"))
							out["pr_auc"] = float("nan")  # Undefined for multiclass currently
					except Exception as e:
						print(f"[evaluate_model] WARNING: Global AUC computation failed: {e}")
						out["roc_auc"], out["pr_auc"] = float("nan"), float("nan")
	return out


def append_metrics_csv(csv_path: str, row: Dict[str, object], header_order: Optional[Iterable[str]] = None) -> None:
	os.makedirs(os.path.dirname(csv_path), exist_ok=True)
	file_exists = os.path.isfile(csv_path)
	# format floats to 4 decimal places; keep blanks for NaN/None
	row_fmt: Dict[str, object] = {}
	for k, v in row.items():
		if isinstance(v, float):
			if v == v and v not in (float('inf'), float('-inf')):
				row_fmt[k] = round(v, 4)
			else:
				row_fmt[k] = ""
		else:
			row_fmt[k] = v
	with open(csv_path, "a", newline="", encoding="utf-8") as f:
		writer = csv.DictWriter(f, fieldnames=list(header_order) if header_order else list(row_fmt.keys()))
		if not file_exists:
			writer.writeheader()
		writer.writerow(row_fmt)
