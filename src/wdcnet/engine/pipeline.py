"""Experiment pipeline: config merge and orchestration entry point.

This module centralizes experiment execution so that scripts/train.py can be a
thin CLI wrapper. It delegates model/data construction and training loops to
engine submodules (builders, batch, trainer) to keep concerns separated.
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, Callable, TYPE_CHECKING

import torch
from torch.utils.data import DataLoader

from omegaconf import DictConfig, OmegaConf

if TYPE_CHECKING:
    from wdcnet.utils.checkpoint import BestModelTracker

# Ensure repo root is on sys.path so that 'scripts' can be imported here
_THIS = Path(__file__).resolve()
_ROOT = _THIS.parents[3]  # .../project
if str(_ROOT) not in sys.path:
    sys.path.append(str(_ROOT))

from wdcnet.utils.config import load_yaml, merge_configs_with_experiment as _merge_cfg_impl
from wdcnet.engine.optim import create_optimizer
from wdcnet.engine.hooks import Hook, EarlyStoppingHook

# Delegate concrete work to dedicated modules
from wdcnet.engine.builders import build_model, make_dataloaders
from wdcnet.engine.batch import build_prepare_batch
from wdcnet.engine.trainer import train_supervised, train_mean_teacher_wdselc
from wdcnet.utils.visualization import plot_train_val_curves
from wdcnet.utils.checkpoint import load_checkpoint
from wdcnet.utils.confusion_matrix_plot import compute_confusion_matrix_from_loader, plot_confusion_matrices_all_modes


def _timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _plot_best_confusion_matrix(
    model: torch.nn.Module,
    loaders: Dict[str, DataLoader],
    tracker: "BestModelTracker",
    device: str,
    prepare_batch_fn: Callable,
    out_dir: Path,
    model_cfg: Dict,
) -> None:
    """Plot confusion matrix for validation set at best epoch."""
    if tracker is None or "val" not in loaders or tracker.best_path is None or tracker.best_epoch is None:
        return
    
    try:
        # Load best checkpoint
        ckpt = load_checkpoint(tracker.best_path, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        print(f"[confusion_matrix] Loaded best model from epoch {tracker.best_epoch}")
        
        # Get number of classes from model config
        num_classes = int(model_cfg.get("num_classes", 2))
        class_names = [f"Class {i}" for i in range(num_classes)]
        if num_classes == 2:
            class_names = ["Normal", "Abnormal"]
        
        # Compute confusion matrix
        cm = compute_confusion_matrix_from_loader(
            model=model,
            loader=loaders["val"],
            device=device,
            num_classes=num_classes,
            prepare_batch=prepare_batch_fn,
        )
        
        # Save confusion matrices (raw counts and normalized by true label)
        cm_dir = out_dir / "confusion_matrices"
        plot_confusion_matrices_all_modes(
            cm=cm,
            class_names=class_names,
            save_dir=cm_dir,
            prefix=f"confusion_matrix_epoch{tracker.best_epoch}",
        )
        print(f"[confusion_matrix] Saved confusion matrices to {cm_dir}")
    except Exception as e:
        print(f"[confusion_matrix] Failed to plot confusion matrix: {e}")


def _prepare_output_dir(exp_name: str) -> Path:
    out_root = _ROOT / "output"
    out_root.mkdir(parents=True, exist_ok=True)
    out_dir = out_root / f"{_timestamp()}_{exp_name}"
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def _initialize_lazy_modules(model: torch.nn.Module, model_cfg: Dict, wd, input_size: tuple[int, ...]) -> None:
    if not getattr(model, "use_multi_stream", False):
        return
    if len(input_size) != 3:
        return

    channels, height, width = input_size
    dummy_raw = torch.zeros(1, channels, height, width)
    low, raw, high = wd(dummy_raw)
    dummy_inputs = {}
    for stream_name, tensor in (("low", low), ("raw", raw), ("high", high)):
        if stream_name in tuple(model_cfg.get("streams", ("low", "raw", "high"))):
            dummy_inputs[stream_name] = tensor

    was_training = model.training
    model.eval()
    with torch.no_grad():
        _ = model(dummy_inputs)
    if was_training:
        model.train()


def merge_configs_with_experiment(cfg: DictConfig) -> Dict:
    """Compatibility wrapper: delegate to utils.config.merge_configs_with_experiment.

    Kept to avoid breaking existing imports/tests while centralizing the impl in utils.
    """
    return _merge_cfg_impl(cfg)


## Slimmed: training loops and builders are delegated to engine.trainer/builders/batch


def run_experiment(cfg: DictConfig) -> Path:
    merged = merge_configs_with_experiment(cfg)
    exp = merged.get("experiment", {})
    exp_name = exp.get("name", "exp")

    out_dir = _prepare_output_dir(exp_name)
    with open(out_dir / "config_merged.yaml", "w", encoding="utf-8") as f:
        f.write(OmegaConf.to_yaml(OmegaConf.create(merged)))

    def _safe_get(d: Dict, *keys, default=None):
        cur = d
        for k in keys:
            if not isinstance(cur, dict) or k not in cur:
                return default
            cur = cur[k]
        return cur

    dataset_cfg = merged["dataset"]
    model_cfg = merged["model"]
    encoder_cfg = merged.get("encoder") or {}
    fusion_cfg = merged.get("fusion") or {}
    train_sup = merged.get("train") or {}
    dl_cfg = (train_sup or {}).get("dataloader", {})
    opt_cfg = (train_sup or {}).get("optimizer", {})
    transforms_cfg = merged.get("transforms") or {}
    train_cfg_all = (merged.get("train", {}) or {})
    train_training = (train_cfg_all.get("training", {}) or {})
    _raw_epochs = train_training.get("epochs")
    if _raw_epochs is None:
        try:
            fallback_path = _ROOT / "configs" / "train" / "supervised.yaml"
            if fallback_path.exists():
                fb = load_yaml(fallback_path.as_posix()) or {}
                fb_train = (fb.get("training") or {})
                fb_epochs = fb_train.get("epochs")
                if fb_epochs is not None:
                    train_epochs = int(fb_epochs)
                else:
                    train_epochs = 1
            else:
                train_epochs = 1
        except Exception:
            train_epochs = 1
    else:
        train_epochs = int(_raw_epochs)
    train_device = str(train_training.get("device", "cpu"))
    label_smoothing = float(train_training.get("label_smoothing", 0.0))

    print("=== Active Hyperparameters ===")
    print({
        "exp": {"name": exp_name, "seed": exp.get("seed", 42)},
        "dataset": {
            "name": _safe_get(dataset_cfg, "dataset", "name", default=_safe_get(dataset_cfg, "name", default="")),
            "split_dir": _safe_get(dataset_cfg, "dataset", "split_dir", default=_safe_get(dataset_cfg, "split_dir", default="")),
            "input_size": _safe_get(dataset_cfg, "dataset", "input_size", default=_safe_get(dataset_cfg, "input_size", default=[])),
            "batch_size": dl_cfg.get("batch_size", 16),
            "num_workers": dl_cfg.get("num_workers", 2),
        },
        "model": {
            "name": model_cfg.get("name", "wdc_net"),
            "use_multi_stream": model_cfg.get("use_multi_stream", True),
            "streams": model_cfg.get("streams", ["low", "raw", "high"]),
            "num_classes": model_cfg.get("num_classes", 2),
            "encoder_block": encoder_cfg.get("block", "bottleneck"),
            "fusion_type": fusion_cfg.get("type", "pyramid"),
        },
        "transforms": {
            "wavelet": (transforms_cfg.get("wavelet") or {}).get("name", (transforms_cfg.get("wavelet") or {}).get("wavelet", "haar")),
            "standardize_low_high": (transforms_cfg.get("wavelet") or {}).get("standardize_low_high", True),
            "raw_to_-1_1": (transforms_cfg.get("normalize") or {}).get("raw_to_minus1_1", True),
        },
        "optimizer": {"name": opt_cfg.get("name", "adamw"), "lr": opt_cfg.get("lr", 1e-3), "weight_decay": opt_cfg.get("weight_decay", 0.0)},
        "training": {"epochs": train_epochs, "device": train_device},
        "mean_teacher": {"enabled": bool(merged.get("train_mean_teacher")), "epochs": train_epochs} if merged.get("train_mean_teacher") is not None else {"enabled": False},
        "early_stopping": merged.get("early_stopping", {}),
    })

    model = build_model(model_cfg, merged.get("encoder"), merged.get("fusion"))
    loaders, _, kfold_metadata = make_dataloaders(merged, seed=int(exp.get("seed", 42)))
    
    # Save KFold metadata to log folder if present
    if kfold_metadata:
        import json
        metadata_path = out_dir / "kfold_metadata.json"
        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(kfold_metadata, f, ensure_ascii=False, indent=2)
        print(f"[kfold] Saved metadata to {metadata_path}")
    transforms_cfg = merged.get("transforms") or (dataset_cfg.get("transforms") if isinstance(dataset_cfg, dict) else None)
    if "weak_augment" not in merged:
        raise KeyError(
            "Missing 'weak_augment' in experiment config. "
            "Set weak_augment: true to enable training-time augmentation, or false to disable explicitly."
        )
    weak_aug_flag = bool(merged.get("weak_augment"))
    is_mean_teacher = (merged.get("train_mean_teacher") is not None) or (merged.get("train_wd_selc") is not None)

    if is_mean_teacher:
        prepare_batch_train, wd = build_prepare_batch(dataset_cfg, model_cfg, transforms_cfg, weak_augment=False, is_training=False, use_strong_augment=False, mean_teacher_mode=True)
    else:
        prepare_batch_train, wd = build_prepare_batch(dataset_cfg, model_cfg, transforms_cfg, weak_augment=weak_aug_flag, is_training=True, use_strong_augment=False)

    prepare_batch_eval, _ = build_prepare_batch(dataset_cfg, model_cfg, transforms_cfg, weak_augment=False, is_training=False, use_strong_augment=False)
    prepare_batch_train_fn = prepare_batch_train
    prepare_batch_eval_fn = prepare_batch_eval

    dataset_cfg = merged.get("dataset", {})
    input_size = (
        tuple(dataset_cfg.get("input_size"))
        if isinstance(dataset_cfg.get("input_size"), (list, tuple))
        else tuple((dataset_cfg.get("dataset") or {}).get("input_size", [1, 256, 256]))
    )

    _initialize_lazy_modules(model, model_cfg, wd, input_size)

    opt_cfg = (merged.get("train", {}) or {}).get("optimizer", {"name": "adamw", "lr": 1e-3})
    optimizer = create_optimizer(model, opt_cfg)

    log_cfg = merged.get("logging", {})
    best_metric_name = str(log_cfg.get("best_metric", "val_acc"))
    best_maximize = bool(log_cfg.get("maximize", True))
    device = str((merged.get("train", {}) or {}).get("training", {}).get("device", "cpu"))
    f1_average = "macro"

    hooks: list[Hook] = []
    train_cfg = (merged.get("train", {}) or {}).get("training", {})
    es_cfg_training = train_cfg.get("early_stopping") or {}
    es_cfg_toplevel = merged.get("early_stopping") or {}
    es_cfg = es_cfg_training if es_cfg_training else es_cfg_toplevel
    
    if bool(es_cfg.get("enabled", False)):
        monitor = str(es_cfg.get("monitor", best_metric_name))
        mode_str = str(es_cfg.get("mode", "max")).lower()
        if mode_str not in ("max", "min"):
            raise ValueError(f"early_stopping.mode must be 'max' or 'min', got '{mode_str}'")
        patience = int(es_cfg.get("patience", 10))
        if patience < 1:
            raise ValueError(f"early_stopping.patience must be >= 1, got {patience}")
        hooks.append(EarlyStoppingHook(monitor=monitor, patience=patience, mode=mode_str))

    if merged.get("train_mean_teacher") is not None and merged.get("train_wd_selc") is not None:
        tracker = train_mean_teacher_wdselc(
            model=model,
            loaders=loaders,
            device=device,
            optimizer=optimizer,
            out_dir=out_dir,
            f1_average=f1_average,
            prepare_batch_train=prepare_batch_train_fn,
            prepare_batch_eval=prepare_batch_eval_fn,
            wd=wd,
            mt_cfg=merged["train_mean_teacher"],
            wd_selc_cfg=merged.get("train_wd_selc"),
            epochs=train_epochs,
            best_metric_name=best_metric_name,
            best_maximize=best_maximize,
            hooks=hooks,
            input_size=input_size,
            label_smoothing=label_smoothing,
        )
    elif merged.get("train_mean_teacher") is not None:
        tracker = train_mean_teacher_wdselc(
            model=model,
            loaders=loaders,
            device=device,
            optimizer=optimizer,
            out_dir=out_dir,
            f1_average=f1_average,
            prepare_batch_train=prepare_batch_train_fn,
            prepare_batch_eval=prepare_batch_eval_fn,
            wd=wd,
            mt_cfg=merged["train_mean_teacher"],
            wd_selc_cfg=None,
            epochs=train_epochs,
            best_metric_name=best_metric_name,
            best_maximize=best_maximize,
            hooks=hooks,
            input_size=input_size,
            label_smoothing=label_smoothing,
        )
    else:
        epochs = int((merged.get("train", {}) or {}).get("training", {}).get("epochs", 1))
        tracker = train_supervised(
            model=model,
            loaders=loaders,
            device=device,
            optimizer=optimizer,
            out_dir=out_dir,
            f1_average=f1_average,
            prepare_batch_train=prepare_batch_train_fn,
            prepare_batch_eval=prepare_batch_eval_fn,
            best_metric_name=best_metric_name,
            best_maximize=best_maximize,
            label_smoothing=label_smoothing,
            epochs=epochs,
            weak_augment_enabled=False,
            hooks=hooks,
        )

    _plot_best_confusion_matrix(model, loaders, tracker, device, prepare_batch_eval_fn, out_dir, model_cfg)
    try:
        mcsv = out_dir / "metrics.csv"
        if mcsv.is_file():
            plot_train_val_curves(mcsv.as_posix(), out_dir.as_posix())
    except Exception as _:
        pass

    return out_dir
