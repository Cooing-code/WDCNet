"""Set all seeds and deterministic flags for reproducibility."""
from __future__ import annotations

import os
import random
from typing import Optional

import numpy as np
import torch


def set_seed(seed: int = 42, deterministic: bool = False) -> None:
	random.seed(seed)
	np.random.seed(seed)
	torch.manual_seed(seed)
	torch.cuda.manual_seed_all(seed)
	# Some libraries also respect PYTHONHASHSEED
	os.environ["PYTHONHASHSEED"] = str(seed)

	if deterministic:
		torch.backends.cudnn.deterministic = True  # type: ignore[attr-defined]
		torch.backends.cudnn.benchmark = False  # type: ignore[attr-defined]