"""Centralized config schema (keys whitelist) for basic validation.

This is a lightweight, declarative list of allowed keys per section to help
detect typos or unused parameters. It is intentionally minimal and permissive.
"""
from __future__ import annotations

from typing import Dict, Set


def _top_level_keys() -> Set[str]:
    return {
        "experiment",
        "dataset",
        "model",
        "encoder",
        "fusion",
    "train",
        "train_mean_teacher",
        "train_wd_selc",
        "transforms",
        "logging",
        "early_stopping",
        "weak_augment",
    }


def _model_keys() -> Set[str]:
    return {
        "name",
        "type",
        "use_multi_stream",
        "streams",
        "shared_encoder",
        "in_channels",
        "num_classes",
        "head_in_stage",
        "head_from_raw_only",
        # allow dropout knob used by head
        "head_dropout",
    }


def _encoder_keys() -> Set[str]:
    return {
        "name",  # e.g., resnet34
        "depth",
        "block",
        "blocks",
        "in_channels",
        "stage_channels",
        "wrpb",
        "use_differential_downsampling",  # Differential downsampling for low/high streams
    }


def _encoder_wrpb_keys() -> Set[str]:
    return {"use_se", "se_reduction", "droppath_p"}


def _fusion_keys() -> Set[str]:
    return {"type", "out_channels", "num_heads", "use_layernorm", "attention_stages"}


def _dataset_top_keys() -> Set[str]:
    return {"dataset", "augmentations"}


def _dataset_dataset_keys() -> Set[str]:
    return {
        "name",
        "split_dir",
        "image_root",
        "class_to_idx",
        "splits",
        "input_size",
        "extensions",
        "cache_index",
        "preload",
        "grayscale",
    }


def _train_keys() -> Dict[str, Set[str]]:
    return {
        "optimizer": {"name", "lr", "weight_decay"},
        "training": {
            "epochs",
            "device",
            "seed",
            "amp",
            "gradient_clip_norm",
            "label_smoothing",
            "show_progress",
            "lr_scheduler",
        },
        "dataloader": {"batch_size", "num_workers", "pin_memory", "persistent_workers"},
        # Note: logging under train.* is currently unused by pipeline
        "logging": {"exp_name", "output_dir", "save_interval", "log_interval", "checkpoint_best_only"},
    }


def _mean_teacher_keys() -> Set[str]:
    # Mean Teacher training-only knobs consumed by pipeline
    return {
        "ema_momentum_min",
        "ema_momentum_max",
        "consistency_warmup_pct",
        "consistency_max_weight",
        "confidence_threshold",  # FixMatch confidence threshold for pseudo-labeling
        "teacher_augment",
        "student_augment",
        # epochs is deprecated as a separate knob; kept for backward-compat validation only
        "epochs",
        # historically appeared here; now recommended under train_wd_selc.wd_selc.*
        "lambda1",
        "lambda2",
        "temperature",
    }


def _logging_keys() -> Set[str]:
    return {"exp_name", "output_dir", "save_interval", "log_interval", "best_metric", "maximize"}


SCHEMA: Dict[str, object] = {
    "top": _top_level_keys(),
    "model": _model_keys(),
    "encoder": {"__self__": _encoder_keys(), "wrpb": _encoder_wrpb_keys()},
    "fusion": _fusion_keys(),
    "dataset": {"__self__": _dataset_top_keys(), "dataset": _dataset_dataset_keys()},
    "train": _train_keys(),
    "train_mean_teacher": _mean_teacher_keys(),
    "logging": _logging_keys(),
}


def get_schema() -> Dict[str, object]:
    return SCHEMA
