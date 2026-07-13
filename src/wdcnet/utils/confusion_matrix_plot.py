"""Confusion matrix plotting utilities.

Provides functions to compute and plot confusion matrices with multiple normalization modes.
"""
from __future__ import annotations

from typing import Dict, Optional, Literal
from pathlib import Path

import torch
from torch import Tensor
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


def compute_confusion_matrix_from_loader(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: str = "cpu",
    num_classes: int = 2,
    prepare_batch: Optional[callable] = None,
) -> np.ndarray:
    """Compute confusion matrix from a DataLoader.
    
    Args:
        model: Trained model (set to eval mode inside)
        loader: DataLoader for evaluation
        device: Device to run inference on
        num_classes: Number of classes
        prepare_batch: Function to preprocess batch (x, y) = prepare_batch(batch)
        
    Returns:
        Confusion matrix [num_classes, num_classes] as numpy array
    """
    device_t = torch.device(device)
    model.eval()
    
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for batch in loader:
            if prepare_batch is not None:
                x, y = prepare_batch(batch)
            else:
                if isinstance(batch, dict):
                    x, y = batch["image"], batch["label"]
                else:
                    x, y = batch
            
            if isinstance(x, dict):
                x = {k: v.to(device_t) for k, v in x.items()}
            else:
                x = x.to(device_t)
            y = y.to(device_t)
            
            out = model(x)
            logits = out["logits"] if isinstance(out, dict) else out
            preds = logits.argmax(dim=1)
            
            all_preds.append(preds.cpu())
            all_targets.append(y.cpu())
    
    all_preds_cat = torch.cat(all_preds, dim=0).numpy()
    all_targets_cat = torch.cat(all_targets, dim=0).numpy()
    
    # Build confusion matrix
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for pred, target in zip(all_preds_cat, all_targets_cat):
        cm[target, pred] += 1
    
    return cm


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: Optional[list[str]] = None,
    normalize: Literal["none", "true", "pred", "all"] = "none",
    save_path: Optional[Path | str] = None,
    title: Optional[str] = None,
    cmap: str = "Blues",
    figsize: tuple[float, float] = (8, 6),
) -> None:
    """Plot confusion matrix with optional normalization.
    
    Args:
        cm: Confusion matrix [num_classes, num_classes]
        class_names: List of class names for axis labels
        normalize: Normalization mode:
            - "none": Raw counts (default)
            - "true": Normalize by true label (row-wise, recall perspective)
            - "pred": Normalize by predicted label (column-wise, precision perspective)
            - "all": Normalize by total samples
        save_path: Path to save figure (if None, figure is shown)
        title: Custom title for plot
        cmap: Matplotlib colormap name
        figsize: Figure size (width, height)
    """
    num_classes = cm.shape[0]
    if class_names is None:
        class_names = [f"Class {i}" for i in range(num_classes)]
    
    # Normalize if requested
    cm_display = cm.astype(float)
    if normalize == "true":
        # Normalize by row (true label)
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_display = np.divide(cm_display, row_sums, where=row_sums != 0)
    elif normalize == "pred":
        # Normalize by column (predicted label)
        col_sums = cm.sum(axis=0, keepdims=True)
        cm_display = np.divide(cm_display, col_sums, where=col_sums != 0)
    elif normalize == "all":
        # Normalize by total
        total = cm.sum()
        cm_display = cm_display / total if total > 0 else cm_display
    
    # Create figure
    fig, ax = plt.subplots(figsize=figsize)
    
    # Plot heatmap
    # Ensure integer format for raw counts, float format for normalized
    fmt_str = ".2f" if normalize != "none" else ".0f"
    sns.heatmap(
        cm_display,
        annot=True,
        fmt=fmt_str,
        cmap=cmap,
        xticklabels=class_names,
        yticklabels=class_names,
        cbar=True,
        square=True,
        ax=ax,
    )
    
    # Set labels and title
    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.set_ylabel("True Label", fontsize=12)
    
    if title is None:
        if normalize == "none":
            title = "Confusion Matrix (Raw Counts)"
        elif normalize == "true":
            title = "Confusion Matrix (Normalized by True Label)"
        elif normalize == "pred":
            title = "Confusion Matrix (Normalized by Predicted Label)"
        else:
            title = "Confusion Matrix (Normalized by Total)"
    
    ax.set_title(title, fontsize=14, fontweight="bold")
    
    plt.tight_layout()
    
    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[plot_confusion_matrix] Saved to {save_path}")
        plt.close(fig)
    else:
        plt.show()


def plot_confusion_matrices_all_modes(
    cm: np.ndarray,
    class_names: Optional[list[str]] = None,
    save_dir: Optional[Path | str] = None,
    prefix: str = "confusion_matrix",
    cmap: str = "Blues",
) -> None:
    """Plot confusion matrix in all normalization modes and save to directory.
    
    Args:
        cm: Confusion matrix [num_classes, num_classes]
        class_names: List of class names
        save_dir: Directory to save figures (required)
        prefix: Filename prefix (default: "confusion_matrix")
        cmap: Matplotlib colormap
    """
    if save_dir is None:
        raise ValueError("save_dir must be provided")
    
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # Plot all modes
    modes = [
        ("none", "Raw Counts"),
        ("true", "Normalized by True Label (Recall)"),
    ]
    
    for mode, title_suffix in modes:
        save_path = save_dir / f"{prefix}_{mode}.png"
        plot_confusion_matrix(
            cm=cm,
            class_names=class_names,
            normalize=mode,  # type: ignore
            save_path=save_path,
            title=f"Confusion Matrix - {title_suffix}",
            cmap=cmap,
        )
