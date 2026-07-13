from __future__ import annotations

"""Builders: model and dataloaders.

This module centralizes construction of models and dataloaders so that
pipeline/experiment code remains thin and orchestration-only.
"""

from typing import Dict, Optional, Tuple

import torch
from torch import nn
from torch.utils.data import DataLoader

from wdcnet.utils.registry import MODEL_REGISTRY, DATASET_REGISTRY
from wdcnet.data.datasets import build_split_dataset_from_cfg
from wdcnet.models.encoders.tv_resnet import TVResNet18Encoder, TVResNet34Encoder
import os
import yaml


def _ensure_fusion_cfg(fusion_cfg: Optional[Dict]) -> Optional[Dict]:
    """Ensure fusion config is fully populated when type=pyramid.

    - Loads configs/model/fusion_pyramid.yaml when config_path is given or fields missing.
    - Returns a plain dict with out_channels, num_heads, attention_stages for factory use.
    """
    if not fusion_cfg:
        return None
    ftype = str(fusion_cfg.get("type", "")).lower()
    if ftype != "pyramid":
        return fusion_cfg

    base = {}
    cfg_path = fusion_cfg.get("config_path")
    if cfg_path and os.path.isfile(cfg_path):
        try:
            with open(cfg_path, "r", encoding="utf-8") as f:
                base = yaml.safe_load(f) or {}
        except Exception:
            base = {}

    out_channels = fusion_cfg.get("out_channels", base.get("out_channels", {}))
    num_heads = fusion_cfg.get("num_heads", base.get("num_heads", 4))
    attention_stages = fusion_cfg.get("attention_stages", base.get("attention_stages"))
    return {"out_channels": out_channels, "num_heads": num_heads, "attention_stages": attention_stages}


def build_model(model_cfg: Dict, encoder_cfg: Optional[Dict], fusion_cfg: Optional[Dict]) -> nn.Module:
    """Factory to build the paper-facing models."""
    name = str(model_cfg.get("name") or model_cfg.get("type") or "wdc_net").lower()
    # Ensure fusion config for pyramid is fully loaded regardless of registry/fallback path
    fusion_cfg_full = _ensure_fusion_cfg(fusion_cfg)
    if MODEL_REGISTRY.has(name):
        return MODEL_REGISTRY.get(name)(model_cfg, fusion_cfg_full, encoder_cfg=encoder_cfg)
    # Fallback kept for backward compatibility
    from wdcnet.models.wdc_net import build_wdcnet_from_configs
    from wdcnet.models.encoders.wrpb_resnet import WRPBResNetEncoder

    if not encoder_cfg:
        raise ValueError("encoder configuration must specify 'name' or 'block'")
    name = str(encoder_cfg.get("name", "")).lower()
    block = str(encoder_cfg.get("block", "")).lower()

    if name in ("tv_resnet18", "resnet18_tv", "torchvision_resnet18"):
        name = "resnet18"
    if name in ("tv_resnet34", "resnet34_tv", "torchvision_resnet34", "tv_resnet", "resnet", "resnet_tv", "torchvision_resnet"):
        name = "resnet34"
    if block in ("wrpb",):
        block = "wdc_net"

    if name == "resnet18" or block == "resnet18":
        encoder_cls = TVResNet18Encoder  # type: ignore[assignment]
    elif name == "resnet34" or block == "resnet34":
        encoder_cls = TVResNet34Encoder  # type: ignore[assignment]
    elif name == "wdc_net" or block == "wdc_net":
        encoder_cls = WRPBResNetEncoder
    else:
        raise ValueError(f"Unsupported encoder backbone: name={name!r}, block={block!r}")

    return build_wdcnet_from_configs(model_cfg, fusion_cfg_full, encoder_cls=encoder_cls, encoder_cfg=encoder_cfg)


def _collate_with_resize(batch, target_size):
    """Custom collate_fn that resizes images to uniform size before stacking.
    
    Handles variable-sized images by resizing to target_size before batching.
    This prevents 'storage not resizable' errors when images have different dimensions.
    
    Args:
        batch: List of samples from dataset (each sample is a dict with 'image', 'label', 'path')
        target_size: Tuple (H, W) for target image size
    
    Returns:
        Batched dict with:
            - 'image': Tensor [B, C, H, W]
            - 'label': Tensor [B]
            - 'path': List[str]
    """
    import torch.nn.functional as F
    
    # Extract and resize images
    images = []
    labels = []
    paths = []
    
    H, W = target_size
    for sample in batch:
        img = sample['image']  # [C, H', W'] or [1, H', W']
        
        # Resize if needed
        if img.shape[-2:] != (H, W):
            # Handle both [C,H,W] and potential batch dimension
            if img.dim() == 3:
                img = F.interpolate(img.unsqueeze(0), size=(H, W), mode='bilinear', align_corners=False).squeeze(0)
            else:
                img = F.interpolate(img, size=(H, W), mode='bilinear', align_corners=False)
        
        images.append(img)
        labels.append(sample['label'])
        paths.append(sample['path'])
    
    # Stack into batches
    images_batch = torch.stack(images, dim=0)  # [B, C, H, W]
    labels_batch = torch.tensor(labels, dtype=torch.long)  # [B]
    
    return {'image': images_batch, 'label': labels_batch, 'path': paths}


def make_dataloaders(cfg_all: Dict, seed: int = 42) -> Tuple[Dict[str, DataLoader], Dict[str, int], Optional[Dict]]:
    """Construct dataloaders for train/val/test splits based on dataset config.
    
    Returns:
        loaders: Dict of DataLoaders for each split
        lengths: Dict of dataset sizes for each split
        metadata: Optional metadata dict (only for k-fold mode, contains fold info and sample paths)
    """
    from torch.utils.data import DataLoader, RandomSampler, SequentialSampler
    from functools import partial

    ds_cfg_all = cfg_all["dataset"]
    ds_name = None
    if isinstance(ds_cfg_all, dict):
        ds_name = ds_cfg_all.get("name_in_registry") or ds_cfg_all.get("name_registry")
    if ds_name and DATASET_REGISTRY.has(str(ds_name)):
        datasets = DATASET_REGISTRY.get(str(ds_name))(ds_cfg_all)
        metadata = None
    else:
        datasets, metadata = build_split_dataset_from_cfg(ds_cfg_all)

    dl_cfg = (cfg_all.get("train", {}) or {}).get("dataloader", {})
    batch_size = int(dl_cfg.get("batch_size", 16))
    num_workers = int(dl_cfg.get("num_workers", 2))
    pin_memory = bool(dl_cfg.get("pin_memory", False))
    persistent_workers = bool(dl_cfg.get("persistent_workers", False))
    
    # Extract target image size from dataset config for collate_fn
    # Support both flat and nested config structures
    if isinstance(ds_cfg_all, dict):
        input_size = ds_cfg_all.get("input_size")
        if input_size is None:
            # Try nested dataset.input_size
            nested_ds = ds_cfg_all.get("dataset", {})
            input_size = nested_ds.get("input_size", [1, 224, 224])
    else:
        input_size = [1, 224, 224]  # Fallback default
    
    # Extract (H, W) from input_size [C, H, W]
    if isinstance(input_size, (list, tuple)) and len(input_size) >= 3:
        target_H, target_W = int(input_size[1]), int(input_size[2])
    else:
        target_H, target_W = 224, 224  # Fallback
    
    # Create custom collate_fn with target size bound
    collate_fn = partial(_collate_with_resize, target_size=(target_H, target_W))

    loaders: Dict[str, DataLoader] = {}
    lengths: Dict[str, int] = {}
    for split, ds in datasets.items():
        if split == "train":
            sam = RandomSampler(ds, generator=torch.Generator().manual_seed(seed))
        else:
            sam = SequentialSampler(ds)
        bs = batch_size if split == "train" else max(1, batch_size * 2)
        loaders[split] = DataLoader(
            ds, 
            sampler=sam, 
            batch_size=bs, 
            num_workers=num_workers,
            pin_memory=pin_memory, 
            persistent_workers=persistent_workers,
            collate_fn=collate_fn,  # Use custom collate for variable-sized images
        )
        lengths[split] = len(ds)
    return loaders, lengths, metadata


# Note: unlabeled splitting removed; dataset assumed fully labeled.
