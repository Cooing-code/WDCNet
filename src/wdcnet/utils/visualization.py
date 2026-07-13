"""
Minimal visualization utilities for training logs.

Features:
- Read metrics.csv and plot train/val curves for loss and acc.
"""

from __future__ import annotations

import csv
import os
from typing import Dict, List, Tuple


def _read_metrics_csv(csv_path: str) -> Dict[str, Dict[str, List[Tuple[int, float]]]]:
	"""Read metrics CSV and return a nested dict:
	{ split: { metric: [(epoch, value), ...] } } for metrics in ['loss','acc'].
	Non-existing metrics are skipped.
	"""
	data: Dict[str, Dict[str, List[Tuple[int, float]]]] = {}
	with open(csv_path, "r", encoding="utf-8") as f:
		reader = csv.DictReader(f)
		for row in reader:
			split = str(row.get("split", "")).strip().lower()
			try:
				epoch = int(float(row.get("epoch", 0)))
			except Exception:
				continue
			for key in ("loss", "acc"):
				if key in row and row[key] not in (None, ""):
					try:
						v = float(row[key])
					except Exception:
						continue
					data.setdefault(split, {}).setdefault(key, []).append((epoch, v))
	# sort by epoch
	for _split in data.values():
		for k in _split:
			_split[k].sort(key=lambda t: t[0])
	return data


def plot_train_val_curves(csv_path: str, out_dir: str | None = None) -> Dict[str, str]:
	"""Plot train/val loss and acc curves from metrics.csv.

	Args:
		csv_path: Path to metrics.csv generated during training.
		out_dir: Optional directory to save plots. Defaults to csv's directory.

	Returns:
		Dict with keys 'loss' and 'acc' pointing to saved PNG file paths (if created).
	"""
	try:
		import matplotlib.pyplot as plt
	except Exception as e:
		raise RuntimeError("matplotlib is required for plotting. Install with: pip install matplotlib") from e

	data = _read_metrics_csv(csv_path)
	out_dir = out_dir or os.path.dirname(csv_path)
	os.makedirs(out_dir, exist_ok=True)

	saved: Dict[str, str] = {}
	for metric in ("loss", "acc"):
		plt.figure(figsize=(6, 4))
		has_any = False
		for split, color in (("train", "tab:blue"), ("val", "tab:orange")):
			series = data.get(split, {}).get(metric)
			if series:
				xs = [e for e, _ in series]
				ys = [v for _, v in series]
				plt.plot(xs, ys, label=f"{split}", color=color)
				has_any = True
		if not has_any:
			plt.close()
			continue
		plt.xlabel("epoch")
		plt.ylabel(metric)
		plt.title(f"{metric} over epochs")
		plt.legend()
		plt.grid(True, alpha=0.3)
		out_path = os.path.join(out_dir, f"metrics_{metric}.png")
		plt.tight_layout()
		plt.savefig(out_path, dpi=150)
		plt.close()
		saved[metric] = out_path

	return saved
