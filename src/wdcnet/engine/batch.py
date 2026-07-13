from __future__ import annotations

"""Batch preparation utilities.

This module builds the prepare_batch callable used by training/evaluation.
"""

from typing import Dict, Optional, Tuple
import torch
from torch import Tensor

from wdcnet.data.transforms.wavelet import WaveletDecomposition
from wdcnet.data.transforms.normalize import normalize_raw


def build_prepare_batch(dataset_cfg: Dict, model_cfg: Dict, transforms_cfg: Optional[Dict] = None, weak_augment: bool = False, is_training: bool = True, use_strong_augment: bool = False, mean_teacher_mode: bool = False) -> Tuple[callable, WaveletDecomposition]:
    """Build prepare_batch function for preprocessing pipeline.
    
    Data flow depends on mode:
    
    Normal mode (supervised baseline):
        1. Extract raw image from batch [0,1]
        2. Resize to target size (H, W)
        3. **Augmentation** (ONLY if is_training=True and augmentation enabled) - on resized [0,1] image
        4. Wavelet decomposition → (low, raw, high) streams
        5. Normalize each stream (standardize low/high, raw to [-1,1])
        6. Return stream dict {low, raw, high} or single tensor
    
    Mean Teacher mode (mean_teacher_mode=True):
        1. Extract raw image from batch [0,1]
        2. Resize to target size (H, W)
        3. **STOP HERE** - Return resized raw image WITHOUT wavelet/normalize
        4. Augmentation/wavelet/normalize will be done in train_step_mean_teacher
    
    Augmentation happens after resize and before wavelet decomposition.
    In Mean Teacher mode, prepare_batch only resizes to avoid double augmentation.
    
    Args:
        weak_augment: If True, enable weak augmentation (for supervised baseline)
        is_training: If True, apply augmentation; if False, skip augmentation (for val/test)
        use_strong_augment: If True, use strong augmentation instead of weak (for Mean Teacher supervised branch)
        mean_teacher_mode: If True, only resize (no wavelet/normalize), return raw image for train_step to process
    """
    import torch.nn.functional as F
    from wdcnet.data.transforms.augmentations import build_weak_augment, build_strong_augment
    
    # Support both flat and nested dataset config shape
    input_size = (
        tuple(dataset_cfg.get("input_size"))
        if isinstance(dataset_cfg.get("input_size"), (list, tuple))
        else tuple((dataset_cfg.get("dataset") or {}).get("input_size", [1, 256, 256]))
    )
    _, H, W = input_size
    use_multi = bool(model_cfg.get("use_multi_stream", True))
    shared_encoder = bool(model_cfg.get("shared_encoder", False))
    streams = tuple(model_cfg.get("streams", ["low", "raw", "high"]))
    tcfg = transforms_cfg or {}
    wavelet_cfg = (tcfg.get("wavelet") if isinstance(tcfg.get("wavelet"), dict) else {}) or {}
    standardize_low_high = bool(wavelet_cfg.get("standardize_low_high", True))
    # Default to 'haar' to match WaveletDecomposition default and avoid mixed-family behavior
    wavelet_name = str(wavelet_cfg.get("name", wavelet_cfg.get("wavelet", "haar")))
    normalize_cfg = (tcfg.get("normalize") if isinstance(tcfg.get("normalize"), dict) else {}) or {}
    raw_to_minus1_1 = bool(normalize_cfg.get("raw_to_minus1_1", True))

    wd = WaveletDecomposition(wavelet=wavelet_name, standardize_low_high=standardize_low_high)

    # If ImageNet preprocessing is requested or model expects 3 channels,
    # adapt grayscale input to RGB by channel repeating BEFORE augmentation/wavelet.
    need_rgb = False
    try:
        if isinstance(transforms_cfg, dict) and transforms_cfg.get("imagenet") is not None:
            need_rgb = True
    except Exception:
        pass
    m_in_ch = int(model_cfg.get("in_channels", 1)) if isinstance(model_cfg, dict) else 1
    if m_in_ch == 3:
        need_rgb = True
    
    # Build augmentation function if enabled
    # Choose strong or weak augmentation based on parameters
    aug_fn = None
    if use_strong_augment:
        aug_fn = build_strong_augment()
    elif weak_augment:
        aug_fn = build_weak_augment(use_crop=False)
    _is_training = is_training  # Capture training mode in closure

    def resize_img(img: Tensor) -> Tensor:
        # Supports both [C,H,W] and [B,C,H,W]
        if img.shape[-2:] != (H, W):
            if img.dim() == 3:
                img = F.interpolate(img.unsqueeze(0), size=(H, W), mode="bilinear", align_corners=False).squeeze(0)
            elif img.dim() == 4:
                img = F.interpolate(img, size=(H, W), mode="bilinear", align_corners=False)
            else:
                raise ValueError(f"Unexpected image tensor shape: {tuple(img.shape)}")
        return img

    def prepare(batch) -> Tuple[Dict[str, Tensor] | Tensor, Tensor]:
        """Prepare batch: resize → [augment] → [wavelet] → [normalize].
        
        In mean_teacher_mode: only resize, return raw image
        In normal mode: full pipeline with optional augmentation
        """
        if isinstance(batch, dict):
            x, y = batch["image"], torch.as_tensor(batch["label"], dtype=torch.long)
        else:
            x, y = batch
        # x can be [B,1,H,W] or [1,H,W]; normalize to at least 3D then resize
        if x.dim() == 3:
            x = x.unsqueeze(0)
        
        # Step 1: Resize to target size
        x = resize_img(x)
        
        # Mean Teacher mode: STOP here, return resized raw image (augmentation/wavelet done in train_step)
        if mean_teacher_mode:
            # Ensure tensor is contiguous for DataLoader collation
            return x.contiguous(), y
        
        # Optional: adapt to RGB first if requested
        if need_rgb and x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)

        # Step 2: Apply augmentation ONLY during training
        if _is_training and aug_fn is not None:
            x = aug_fn(x)
        
        # Step 3: Wavelet decomposition on (augmented if training) image
        if use_multi:
            low, raw, high = wd(x)
            # 如果共享编码器启用，则将 low/high 对齐到 raw 的空间尺寸
            if shared_encoder:
                Hr, Wr = raw.shape[-2], raw.shape[-1]
                if low.shape[-2:] != (Hr, Wr):
                    low = F.interpolate(low, size=(Hr, Wr), mode="bilinear", align_corners=False).contiguous()
                if high.shape[-2:] != (Hr, Wr):
                    high = F.interpolate(high, size=(Hr, Wr), mode="bilinear", align_corners=False).contiguous()
            # Ensure all tensors are contiguous and have independent storage for DataLoader collation
            low = low.contiguous()
            raw = raw.contiguous()
            high = high.contiguous()
            raw_in = normalize_raw(raw, to_minus1_1=raw_to_minus1_1).contiguous()
            inp: Dict[str, Tensor] = {}
            if "low" in streams:
                inp["low"] = low
            if "raw" in streams:
                inp["raw"] = raw_in
            if "high" in streams:
                inp["high"] = high
            return inp, y
        else:
            raw_in = normalize_raw(x, to_minus1_1=raw_to_minus1_1).contiguous()
            return raw_in, y

    return prepare, wd
