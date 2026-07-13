"""Basic logger setup.

Provides a get_logger() helper and optional adapters can be added later.
"""
from __future__ import annotations

import logging
from typing import Optional


def get_logger(name: Optional[str] = None, level: int = logging.INFO) -> logging.Logger:
	logger = logging.getLogger(name if name else "wdcnet")
	if not logger.handlers:
		logger.setLevel(level)
		ch = logging.StreamHandler()
		ch.setLevel(level)
		fmt = logging.Formatter("[%(asctime)s] %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")
		ch.setFormatter(fmt)
		logger.addHandler(ch)
		logger.propagate = False
	return logger