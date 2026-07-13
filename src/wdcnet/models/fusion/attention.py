"""Cross-attention for 2D feature maps.

Implements a lightweight multi-head scaled dot-product cross-attention where:
- Q comes from one feature map (query branch)
- K,V come from another feature map (key/value branch)

This module is used by PyramidFusion to perform bidirectional enhancement
between low-frequency and high-frequency branches at each stage.
"""
from __future__ import annotations

from typing import Optional

import torch
from torch import nn, Tensor
import torch.nn.functional as F


class CrossAttention2D(nn.Module):
	def __init__(
		self,
		dim_q: int,
		dim_kv: int,
		num_heads: int = 4,
		dim_out: Optional[int] = None,
		attn_drop: float = 0.0,
		proj_drop: float = 0.0,
		max_tokens: int = 2048,
	) -> None:
		super().__init__()
		assert dim_q % num_heads == 0, "dim_q must be divisible by num_heads"
		assert dim_kv % num_heads == 0, "dim_kv must be divisible by num_heads"
		self.num_heads = num_heads
		# Use a shared per-head dim to avoid einsum mismatch when dim_q != dim_kv
		self.head_dim = min(dim_q // num_heads, dim_kv // num_heads)
		self.inner_dim = self.num_heads * self.head_dim
		self.scale = (self.head_dim) ** -0.5
		self.max_tokens = int(max_tokens)

		self.q_proj = nn.Conv2d(dim_q, self.inner_dim, kernel_size=1, bias=False)
		self.k_proj = nn.Conv2d(dim_kv, self.inner_dim, kernel_size=1, bias=False)
		self.v_proj = nn.Conv2d(dim_kv, self.inner_dim, kernel_size=1, bias=False)

		out_dim = dim_out or dim_q
		self.out_proj = nn.Conv2d(self.inner_dim, out_dim, kernel_size=1, bias=False)
		self.attn_drop = nn.Dropout(attn_drop) if attn_drop > 0 else nn.Identity()
		self.proj_drop = nn.Dropout(proj_drop) if proj_drop > 0 else nn.Identity()

	def forward(self, x_q: Tensor, x_kv: Tensor) -> Tensor:
		"""Compute cross-attention with dynamic spatial downsampling to cap tokens.

		If either query or key/value feature map has more tokens than `self.max_tokens`,
		downsample spatially by 2x (repeatedly as needed), compute attention at the
		reduced resolution, then upsample the output back to the original query size
		before projection dropout is applied.
		"""
		B, Cq, Hq, Wq = x_q.shape
		B2, Ck, Hk, Wk = x_kv.shape
		assert B == B2, "Batch mismatch"

		# Determine downsample steps to satisfy token cap
		def _tokens(h: int, w: int) -> int:
			return h * w

		Hq_ds, Wq_ds = Hq, Wq
		Hk_ds, Wk_ds = Hk, Wk
		ds_steps = 0
		while max(_tokens(Hq_ds, Wq_ds), _tokens(Hk_ds, Wk_ds)) > self.max_tokens:
			Hq_ds, Wq_ds = (max(1, (Hq_ds + 1) // 2), max(1, (Wq_ds + 1) // 2))
			Hk_ds, Wk_ds = (max(1, (Hk_ds + 1) // 2), max(1, (Wk_ds + 1) // 2))
			ds_steps += 1

		# Apply spatial downsampling if needed (average pooling preserves energy)
		x_q_ds = x_q
		x_kv_ds = x_kv
		if ds_steps > 0:
			for _ in range(ds_steps):
				x_q_ds = F.avg_pool2d(x_q_ds, kernel_size=2, stride=2, ceil_mode=True)
				x_kv_ds = F.avg_pool2d(x_kv_ds, kernel_size=2, stride=2, ceil_mode=True)

		# Projections at (possibly) reduced resolution
		q = self.q_proj(x_q_ds)
		k = self.k_proj(x_kv_ds)
		v = self.v_proj(x_kv_ds)

		Bd, _, Hd, Wd = q.shape
		_, _, Hkd, Wkd = k.shape

		# reshape for SDPA: (B, heads, HW, head_dim)
		q = q.view(Bd, self.num_heads, self.head_dim, Hd * Wd).permute(0, 1, 3, 2)
		k = k.view(Bd, self.num_heads, self.head_dim, Hkd * Wkd).permute(0, 1, 3, 2)
		v = v.view(Bd, self.num_heads, self.head_dim, Hkd * Wkd).permute(0, 1, 3, 2)

		# scaled_dot_product_attention handles scaling/softmax/dropout internally
		dropout_p = self.attn_drop.p if isinstance(self.attn_drop, nn.Dropout) else 0.0
		out = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=dropout_p, is_causal=False)
		# back to (B, inner_dim, H, W)
		out = out.permute(0, 1, 3, 2).contiguous().view(Bd, self.inner_dim, Hd, Wd)
		out = self.out_proj(out)

		# Upsample back to original query resolution if downsampled
		if ds_steps > 0 and (Hd != Hq or Wd != Wq):
			out = F.interpolate(out, size=(Hq, Wq), mode="bilinear", align_corners=False)

		out = self.proj_drop(out)
		return out
