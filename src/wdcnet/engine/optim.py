"""Optimizer factory with a simple registry and parameter grouping."""
from __future__ import annotations

from typing import Dict, Iterable, Tuple, Callable

import torch

# Simple optimizer registry so users can plug custom builders at runtime
OPTIMIZER_REGISTRY: Dict[str, Callable[[Iterable[torch.nn.Parameter], Dict], torch.optim.Optimizer]] = {}


def register_optimizer(name: str):  # pragma: no cover - tiny decorator
	def _inner(fn: Callable[[Iterable[torch.nn.Parameter], Dict], torch.optim.Optimizer]):
		OPTIMIZER_REGISTRY[name.lower()] = fn
		return fn
	return _inner


def separate_weight_decay_params(params: Iterable[torch.nn.Parameter]) -> Tuple[list, list]:
	decay, no_decay = [], []
	for p in params:
		if p.ndim == 1 or p.requires_grad is False:
			no_decay.append(p)
		else:
			decay.append(p)
	return decay, no_decay


def create_optimizer(model: torch.nn.Module, cfg: Dict) -> torch.optim.Optimizer:
	name = str(cfg.get("name", "adamw")).lower()
	lr = float(cfg.get("lr", 1e-3))
	weight_decay = float(cfg.get("weight_decay", 0.0))
	momentum = float(cfg.get("momentum", 0.9))

	decay, no_decay = separate_weight_decay_params(model.parameters())
	param_groups = [
		{"params": decay, "weight_decay": weight_decay},
		{"params": no_decay, "weight_decay": 0.0},
	]

	# Prefer registry if provided
	if name in OPTIMIZER_REGISTRY:
		return OPTIMIZER_REGISTRY[name](param_groups, cfg)

	if name in ("adamw", "adam"):
		return torch.optim.AdamW(param_groups, lr=lr) if name == "adamw" else torch.optim.Adam(param_groups, lr=lr)
	if name == "sgd":
		return torch.optim.SGD(param_groups, lr=lr, momentum=momentum, nesterov=True)
	raise ValueError(f"Unsupported optimizer name: {name}")


# Default registrations mirroring built-ins
@register_optimizer("adamw")
def _build_adamw(params: Iterable[torch.nn.Parameter], cfg: Dict) -> torch.optim.Optimizer:  # pragma: no cover
	lr = float(cfg.get("lr", 1e-3))
	betas = tuple(cfg.get("betas", (0.9, 0.999)))
	return torch.optim.AdamW(params, lr=lr, betas=betas)


@register_optimizer("adam")
def _build_adam(params: Iterable[torch.nn.Parameter], cfg: Dict) -> torch.optim.Optimizer:  # pragma: no cover
	lr = float(cfg.get("lr", 1e-3))
	betas = tuple(cfg.get("betas", (0.9, 0.999)))
	return torch.optim.Adam(params, lr=lr, betas=betas)


@register_optimizer("sgd")
def _build_sgd(params: Iterable[torch.nn.Parameter], cfg: Dict) -> torch.optim.Optimizer:  # pragma: no cover
	lr = float(cfg.get("lr", 1e-2))
	momentum = float(cfg.get("momentum", 0.9))
	weight_decay = float(cfg.get("weight_decay", 0.0))
	nesterov = bool(cfg.get("nesterov", True))
	return torch.optim.SGD(params, lr=lr, momentum=momentum, weight_decay=weight_decay, nesterov=nesterov)
