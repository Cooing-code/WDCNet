"""Unified training CLI without Hydra.

This script only accepts a YAML config file path. All hyperparameters must be
set in YAML files. It delegates to `wdcnet.engine.pipeline.run_experiment`.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main() -> None:
	# ensure src on path
	ROOT = Path(__file__).resolve().parents[1]
	SRC = ROOT / "src"
	if str(SRC) not in sys.path:
		sys.path.append(str(SRC))

	from wdcnet.utils.config import load_yaml
	from wdcnet.engine.pipeline import run_experiment
	from wdcnet.utils.config import validate_config

	parser = argparse.ArgumentParser(description="WDC-Net training (no Hydra)")
	parser.add_argument(
		"--config",
		"-c",
		required=True,
		help="Path to a top-level YAML config (e.g., configs/experiments/stage0_baseline.yaml or configs/defaults.yaml)",
	)
	args = parser.parse_args()

	cfg = load_yaml(args.config)
	# Optional: validate merged config and warn unknown keys
	try:
		validate_config(cfg)  # will print warnings after merging inside pipeline
	except Exception:
		# validation is best-effort and should not block training
		pass

	_ = run_experiment(cfg)


if __name__ == "__main__":
	main()

