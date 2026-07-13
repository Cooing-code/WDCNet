"""Lightweight YAML config loader and model config helpers."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional
import os
from omegaconf import DictConfig, OmegaConf

from .config_schema import get_schema


def load_yaml(path: str | Path) -> Dict[str, Any]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"YAML file not found: {p}")
    try:
        import yaml  # type: ignore
    except Exception as e:  # pragma: no cover - optional dependency
        raise RuntimeError(
            "PyYAML is required to load configuration files. Install with 'pip install pyyaml'"
        ) from e
    with p.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def get_pyramid_out_channels(fusion_cfg: Dict[str, Any]) -> Dict[str, int]:
    out = fusion_cfg.get("out_channels", {}) or {}
    # normalize keys to strings like 'stage1'..'stage4'
    norm: Dict[str, int] = {}
    for k, v in out.items():
        ks = str(k)
        norm[ks] = int(v)
    return norm


def merge_configs_with_experiment(cfg: DictConfig) -> Dict:
    """Merge top-level config with optional experiment file and section overrides.

    This centralizes the merging logic so that training pipelines can import a
    consistent implementation.
    """
    # Accept plain dict and wrap into DictConfig for robustness (tests may pass dict)
    if not OmegaConf.is_config(cfg):
        cfg = OmegaConf.create(cfg)
    repo_root = Path(__file__).resolve().parents[3]
    defaults_path = repo_root / "configs" / "defaults.yaml"

    # For experiment-style configs, start from project defaults so that
    # transforms/logging/early_stopping inherit consistently.
    if defaults_path.exists():
        defaults_cfg = load_yaml(defaults_path)
        cfg = OmegaConf.merge(OmegaConf.create(defaults_cfg), cfg)

    base_cfg = OmegaConf.to_container(cfg, resolve=True)

    exp_path = None
    if isinstance(base_cfg.get("exp"), str):
        exp_path = base_cfg["exp"]
    elif isinstance(base_cfg.get("experiment"), dict) and base_cfg["experiment"].get("config_path"):
        exp_path = base_cfg["experiment"]["config_path"]
    if exp_path:
        exp_cfg = load_yaml(exp_path)
        base_cfg = OmegaConf.merge(OmegaConf.create(base_cfg), OmegaConf.create(exp_cfg))
    # Convert to plain dict if needed
    if OmegaConf.is_config(base_cfg):
        cfg_dict = OmegaConf.to_container(base_cfg, resolve=True)
    else:
        cfg_dict = base_cfg

    def _load_if_path(x):
        return load_yaml(x) if isinstance(x, str) and os.path.splitext(x)[1] in (".yaml", ".yml") else x

    dataset_cfg = _load_if_path(cfg_dict.get("dataset"))
    model_sec = cfg_dict.get("model")
    # Enforce single-source training configuration: do NOT accept an inline 'train' dict inside an experiment
    # However, allow the user to pass a standalone training YAML (like configs/train/supervised.yaml) directly
    # as the top-level config (i.e., cfg is the training dict). To disambiguate, if top-level contains optimizer/training/
    # dataloader and does NOT include model/dataset/encoder keys, treat the dict as the training config.
    if any(k in cfg_dict for k in ("model", "dataset", "encoder")):
        # This is an experiment-like config. Prefer an explicitly provided inline
        # 'train' dictionary if present (tests and some experiments pass inline
        # training overrides). Load it when available, otherwise fallback to
        # defaults below.
        train_cfg = _load_if_path(cfg_dict.get("train"))
    else:
        # No model/dataset: assume the provided file may be a standalone training YAML
        if any(k in cfg_dict for k in ("optimizer", "training", "dataloader")):
            train_cfg = cfg_dict
        else:
            train_cfg = _load_if_path(cfg_dict.get("train"))

    encoder_sec = cfg_dict.get("encoder")
    fusion_sec = cfg_dict.get("fusion")
    # Allow both direct YAML path or {config_path, overrides}
    mt_sec = _load_if_path(cfg_dict.get("train_mean_teacher") or cfg_dict.get("mean_teacher"))
    wd_selc_sec = _load_if_path(cfg_dict.get("train_wd_selc") or cfg_dict.get("wd_selc"))

    def _resolve_section(sec):
        if not sec:
            return None
        if isinstance(sec, dict) and sec.get("config_path"):
            base = load_yaml(sec["config_path"]) if sec["config_path"] else {}
            overrides = sec.get("overrides", {})
            merged = OmegaConf.to_container(
                OmegaConf.merge(OmegaConf.create(base), OmegaConf.create(overrides)), resolve=True
            )
            return merged
        return sec

    # Resolve model section similar to encoder/fusion: support {config_path, overrides}
    model_cfg_raw = None
    if isinstance(model_sec, dict) and model_sec.get("config_path"):
        base_m = load_yaml(model_sec["config_path"]) if model_sec["config_path"] else {}
        overrides_m = model_sec.get("overrides", {})
        model_cfg_raw = OmegaConf.to_container(
            OmegaConf.merge(OmegaConf.create(base_m), OmegaConf.create(overrides_m)), resolve=True
        )
    else:
        model_cfg_raw = _load_if_path(model_sec)

    encoder_cfg = _resolve_section(encoder_sec)
    fusion_cfg = _resolve_section(fusion_sec)
    train_mt_cfg = _resolve_section(mt_sec)
    wd_selc_cfg = _resolve_section(wd_selc_sec)

    # If no explicit train config was provided for an experiment, fall back to the
    # project-wide supervised training defaults (configs/train/supervised.yaml).
    # This makes stage configs (experiments) implicitly use the standard training
    # hyperparameters unless they explicitly override them.
    if train_cfg is None and any(k in cfg_dict for k in ("model", "dataset", "encoder")):
        try:
            default_train = repo_root / "configs" / "train" / "supervised.yaml"
            if default_train.exists():
                train_cfg = load_yaml(str(default_train))
        except Exception:
            # swallow errors to keep merge non-fatal; pipeline will still handle missing train
            train_cfg = train_cfg

    return {
        "experiment": cfg_dict.get("experiment", {}),
        "dataset": dataset_cfg,
        "model": model_cfg_raw,
        "encoder": encoder_cfg,
        "fusion": fusion_cfg,
    "train": train_cfg,
        "train_mean_teacher": train_mt_cfg,
        "train_wd_selc": wd_selc_cfg,
        "transforms": cfg_dict.get("transforms", {}),
        "logging": cfg_dict.get("logging", {}),
        "early_stopping": cfg_dict.get("early_stopping", {}),
        # Pass-through for optional top-level knobs
        "weak_augment": cfg_dict.get("weak_augment", False),
    }

def _flatten_keys(d: Dict, prefix: str = "") -> set[str]:
    keys: set[str] = set()
    for k, v in d.items():
        path = f"{prefix}.{k}" if prefix else str(k)
        keys.add(path)
        if isinstance(v, dict):
            keys |= _flatten_keys(v, path)
    return keys


def validate_config(cfg: Dict | DictConfig) -> None:
    """Best-effort validation: warn about unknown keys likely unused.

    This uses a permissive whitelist from config_schema. It prints warnings but
    does not raise, to avoid blocking runs.
    """
    schema = get_schema()
    # Work on merged config shape to reduce false-positives
    merged = merge_configs_with_experiment(cfg)  # type: ignore[arg-type]

    unknown: list[str] = []
    # Top-level keys
    top_allowed = schema["top"]  # type: ignore[index]
    for k in merged.keys():
        if k not in top_allowed:
            unknown.append(k)

    # Section-specific checks (subset)
    def _check_section(section: str, allowed_keys) -> None:
        sec = merged.get(section)
        if not isinstance(sec, dict):
            return
        if isinstance(allowed_keys, set):
            for k in sec.keys():
                if k not in allowed_keys:
                    unknown.append(f"{section}.{k}")
        elif isinstance(allowed_keys, dict):
            # keys under __self__ are allowed at this level
            self_allowed = allowed_keys.get("__self__", set())
            for k in sec.keys():
                if k not in self_allowed and k not in allowed_keys:
                    unknown.append(f"{section}.{k}")
                elif k in allowed_keys and isinstance(sec.get(k), dict):
                    # nested dict keys validation
                    nested_allowed = allowed_keys[k]
                    for nk in sec[k].keys():
                        if isinstance(nested_allowed, set) and nk not in nested_allowed:
                            unknown.append(f"{section}.{k}.{nk}")

    _check_section("model", schema["model"])  # type: ignore[index]
    _check_section("encoder", schema["encoder"])  # type: ignore[index]
    _check_section("fusion", schema["fusion"])  # type: ignore[index]
    _check_section("dataset", schema["dataset"])  # type: ignore[index]
    _check_section("train", schema["train"])  # type: ignore[index]
    _check_section("train_mean_teacher", schema["train_mean_teacher"])  # type: ignore[index]
    _check_section("logging", schema["logging"])  # type: ignore[index]

    # Known duplicated/unused patterns to highlight explicitly
    hints: list[str] = []
    tsup = merged.get("train") or {}
    if isinstance(tsup, dict) and "logging" in tsup:
        hints.append("train.logging.* is not used by pipeline; use top-level logging instead.")
    model_sec = merged.get("model") or {}
    if isinstance(model_sec, dict) and "fusion" in model_sec:
        hints.append("model.fusion.* fields are ignored; use top-level fusion section.")
    # Mean teacher 'epochs' is deprecated/ignored; single source is train.training.epochs
    mt_sec = merged.get("train_mean_teacher") or {}
    if isinstance(mt_sec, dict) and "epochs" in mt_sec:
        hints.append("train_mean_teacher.epochs is ignored; use train.training.epochs as the single source of truth.")
    # Mean teacher 'epochs' is deprecated in favor of train.training.epochs
    if unknown or hints:
        print("[config] Validation warnings:")
        if unknown:
            print("  - Unknown/unused keys (likely ignored):", sorted(set(unknown)))
        for h in hints:
            print("  - ", h)


"""Config parsing/merging helpers (centralized)."""
