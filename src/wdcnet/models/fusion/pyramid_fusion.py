"""Fusion modules used by WDC-Net."""
from __future__ import annotations

from typing import Dict, Optional, Iterable

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from ...api.base_fusion import BaseFusion, StageFeatures
from .attention import CrossAttention2D


class ECAChannelAttention(nn.Module):
	"""A lightweight ECA module: GAP -> 1D conv (k=3) -> sigmoid -> scale.

	Reference: ECA-Net (CVPR 2020). Here we use a fixed kernel size=3 to avoid
	introducing new hyperparameters; this works well in practice and preserves
	interface simplicity.
	"""

	def __init__(self, channels: int, k_size: int = 3) -> None:
		super().__init__()
		assert k_size % 2 == 1, "ECA kernel size must be odd"
		self.gap = nn.AdaptiveAvgPool2d(1)
		self.conv = nn.Conv1d(1, 1, kernel_size=k_size, padding=k_size // 2, bias=False)
		self.sigmoid = nn.Sigmoid()

	def forward(self, x: Tensor) -> Tensor:
		# x: (B,C,H,W) -> (B,1,C)
		y = self.gap(x).squeeze(-1).transpose(1, 2)  # (B,C,1) -> (B,1,C)
		y = self.conv(y)
		y = self.sigmoid(y)
		y = y.transpose(1, 2).unsqueeze(-1)  # (B,1,C) -> (B,C,1,1)
		return x * y


class ChannelLayerNorm(nn.Module):
	"""LayerNorm over channel dimension for NCHW tensors.

	Applies nn.LayerNorm with normalized_shape=C by permuting to NHWC and back.
	"""

	def __init__(self, num_channels: int) -> None:
		super().__init__()
		self.ln = nn.LayerNorm(num_channels)

	def forward(self, x: Tensor) -> Tensor:
		# x: (B,C,H,W) -> (B,H,W,C)
		x_perm = x.permute(0, 2, 3, 1)
		x_norm = self.ln(x_perm)
		return x_norm.permute(0, 3, 1, 2)


class PyramidFusion(BaseFusion):
	"""Attention-guided pyramid fusion."""

	def __init__(
		self,
		out_channels: Optional[Dict[str, int]] = None,
		heads: int = 4,
		attention_stages: Optional[Iterable[str]] = None,
	) -> None:
		super().__init__()
		self.heads = heads
		self.out_channels = out_channels or {}
		self.qkv: nn.ModuleDict = nn.ModuleDict()  # holds attention and projection per stage
		# If provided, only these stages will use attention; others use simple concat+proj
		self.attention_stages = set(attention_stages) if attention_stages is not None else None

	def _ensure_stage(self, key: str, c_low: int, c_raw: int | None, c_high: int, out_ch: int) -> None:
		if key in self.qkv:
			return
		# Bidirectional attentions
		# Construct attentions with a very large token cap so that stage gating decides usage,
		# rather than mechanical token thresholds.
		attn_lh = CrossAttention2D(c_low, c_high, num_heads=self.heads, dim_out=c_low, max_tokens=10**9)
		attn_hl = CrossAttention2D(c_high, c_low, num_heads=self.heads, dim_out=c_high, max_tokens=10**9)
		# Residual normalizations
		ln_l = ChannelLayerNorm(c_low)
		ln_h = ChannelLayerNorm(c_high)
		# 1x1 projection after concat
		in_concat = c_low + c_high + (c_raw or 0)
		# Simple fusion path modules for non-attention stages: DWConv -> ECA -> 1x1
		simple_dw = nn.Conv2d(in_concat, in_concat, kernel_size=3, padding=1, groups=in_concat, bias=False)
		simple_eca = ECAChannelAttention(in_concat, k_size=3)
		proj = nn.Conv2d(in_concat, out_ch, kernel_size=1, bias=False)
		# Single-stream projection heads (avoid DWConv groups mismatch when only one stream present)
		proj_single_low = nn.Conv2d(c_low, out_ch, kernel_size=1, bias=False)
		proj_single_raw = nn.Conv2d(c_raw, out_ch, kernel_size=1, bias=False) if c_raw is not None else None
		proj_single_high = nn.Conv2d(c_high, out_ch, kernel_size=1, bias=False)
		self.qkv[key] = nn.ModuleDict({
			"attn_lh": attn_lh,
			"attn_hl": attn_hl,
			"ln_l": ln_l,
			"ln_h": ln_h,
			"proj": proj,
			"simple_dw": simple_dw,
			"simple_eca": simple_eca,
			"proj_single_low": proj_single_low,
			"proj_single_high": proj_single_high,
		})
		if proj_single_raw is not None:
			self.qkv[key]["proj_single_raw"] = proj_single_raw

	def forward(
		self,
		feats_low: StageFeatures | None,
		feats_raw: StageFeatures | None,
		feats_high: StageFeatures | None,
	) -> StageFeatures:
		# infer keys
		keys = None
		for d in (feats_low, feats_raw, feats_high):
			if d is not None:
				keys = list(d.keys())
				break
		if keys is None:
			raise ValueError("No features provided to fusion")

		fused: StageFeatures = {}
		# helper: align feature maps to a common spatial size (max H/W among inputs)
		def _align_to_max_size(xs: list[Tensor]) -> list[Tensor]:
			Hs = [t.shape[-2] for t in xs]
			Ws = [t.shape[-1] for t in xs]
			Ht, Wt = max(Hs), max(Ws)
			if len(set(Hs + Ws)) == 1:
				return xs
			return [t if t.shape[-2:] == (Ht, Wt) else F.interpolate(t, size=(Ht, Wt), mode="bilinear", align_corners=False) for t in xs]

		for k in keys:
			xl = feats_low[k] if (feats_low is not None and k in feats_low) else None
			xr = feats_raw[k] if (feats_raw is not None and k in feats_raw) else None
			xh = feats_high[k] if (feats_high is not None and k in feats_high) else None

			# If attention is requested for this stage, require both low & high present
			if (self.attention_stages is None or k in self.attention_stages) and (xl is None or xh is None):
				raise RuntimeError(
					f"Fusion stage '{k}' requires both 'low' and 'high' streams for attention but one is missing (low={xl is not None}, high={xh is not None}). "
					"Check wavelet decomposition and encoder stream configuration."
				)

			# If not an attention stage and one of low/high missing, reduce to concat path explicitly (no silent attention downgrade)
			if xl is None or xh is None:
				parts = [t for t in (xl, xr, xh) if t is not None]
				if not parts:
					continue
				parts = _align_to_max_size(parts)
				in_ch = sum(p.shape[1] for p in parts)
				out_ch = self.out_channels.get(k, in_ch)
				self._ensure_stage(
					k,
					parts[0].shape[1],
					xr.shape[1] if xr is not None else None,
					parts[-1].shape[1],
					out_ch,
				)
				self.qkv[k] = self.qkv[k].to(parts[0].device)
				if len(parts) == 1:
					if xr is not None and ("proj_single_raw" in self.qkv[k]):
						proj_single = self.qkv[k]["proj_single_raw"]
					elif xl is not None:
						proj_single = self.qkv[k]["proj_single_low"]
					else:
						proj_single = self.qkv[k]["proj_single_high"]
					proj_single = proj_single.to(parts[0].device)
					fused[k] = proj_single(parts[0])
				else:
					simple_dw: nn.Conv2d = self.qkv[k]["simple_dw"]  # type: ignore[assignment]
					simple_eca: ECAChannelAttention = self.qkv[k]["simple_eca"]  # type: ignore[assignment]
					proj = self.qkv[k]["proj"]
					x = torch.cat(parts, dim=1)
					x = simple_dw(x)
					x = simple_eca(x)
					fused[k] = proj(x)
				continue

			# ensure per-stage modules exist
			out_ch = self.out_channels.get(k, xl.shape[1])
			self._ensure_stage(k, xl.shape[1], xr.shape[1] if xr is not None else None, xh.shape[1], out_ch)
			# align device for lazily-created per-stage modules
			self.qkv[k] = self.qkv[k].to(xl.device)
			attn_lh: CrossAttention2D = self.qkv[k]["attn_lh"]  # type: ignore[assignment]
			attn_hl: CrossAttention2D = self.qkv[k]["attn_hl"]  # type: ignore[assignment]
			ln_l: ChannelLayerNorm = self.qkv[k]["ln_l"]  # type: ignore[assignment]
			ln_h: ChannelLayerNorm = self.qkv[k]["ln_h"]  # type: ignore[assignment]
			proj: nn.Module = self.qkv[k]["proj"]
			simple_dw: nn.Conv2d = self.qkv[k]["simple_dw"]  # type: ignore[assignment]
			simple_eca: ECAChannelAttention = self.qkv[k]["simple_eca"]  # type: ignore[assignment]

			# Stage-aware attention gating: only apply attention on configured stages.
			use_attn = (self.attention_stages is None) or (k in self.attention_stages)
			if use_attn:
				# Residual + LayerNorm around attention outputs
				xl_enh = xl + ln_l(attn_lh(xl, xh))
				xh_enh = xh + ln_h(attn_hl(xh, xl))
				parts = [xl_enh]
				if xr is not None:
					parts.append(xr)
				parts.append(xh_enh)
				# align spatial sizes before concat
				parts = _align_to_max_size(parts)
				fused[k] = proj(torch.cat(parts, dim=1))
			else:
				# Simple concat without attention for this stage: DWConv -> ECA -> 1x1
				parts = [t for t in (xl, xr, xh) if t is not None]
				parts = _align_to_max_size(parts)
				x = torch.cat(parts, dim=1)
				x = simple_dw(x)
				x = simple_eca(x)
				fused[k] = proj(x)
		return fused


class SimpleConcatFusion(BaseFusion):
	"""A pragmatic fallback fusion: concatenate channels per stage then 1x1 conv.

	If a stream is missing, it is skipped. If only one stream is present,
	features are passed through unchanged.
	"""

	def __init__(self, out_channels: Optional[Dict[str, int]] = None) -> None:
		super().__init__()
		self.proj = nn.ModuleDict()
		self.dw = nn.ModuleDict()
		self.eca = nn.ModuleDict()
		self.out_channels = out_channels or {}

	def _ensure_simple(self, key: str, in_ch: int) -> tuple[nn.Module, nn.Module, nn.Module]:
		if key not in self.proj:
			out_ch = self.out_channels.get(key, in_ch)
			self.proj[key] = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
			self.dw[key] = nn.Conv2d(in_ch, in_ch, kernel_size=3, padding=1, groups=in_ch, bias=False)
			self.eca[key] = ECAChannelAttention(in_ch, k_size=3)
		return self.dw[key], self.eca[key], self.proj[key]

	def forward(
		self,
		feats_low: StageFeatures | None,
		feats_raw: StageFeatures | None,
		feats_high: StageFeatures | None,
	) -> StageFeatures:
		# Collect available streams
		keys = None
		for d in (feats_low, feats_raw, feats_high):
			if d is not None:
				keys = list(d.keys())
				break
		if keys is None:
			raise ValueError("No features provided to fusion")

		fused: StageFeatures = {}
		for k in keys:
			feats = []
			for d in (feats_low, feats_raw, feats_high):
				if d is not None and k in d:
					feats.append(d[k])
			if not feats:
				continue
			if len(feats) == 1:
				# Single-stream: avoid DWConv groups mismatch; only apply 1x1 projection
				in_ch = feats[0].shape[1]
				_, _, proj = self._ensure_simple(k, in_ch)
				self.proj[k] = proj.to(feats[0].device)
				fused[k] = self.proj[k](feats[0])
			else:
				x = torch.cat(feats, dim=1)
				dw, eca, proj = self._ensure_simple(k, x.shape[1])
				# align lazily-created modules to input device
				self.dw[k] = dw.to(x.device)
				self.eca[k] = eca.to(x.device)
				self.proj[k] = proj.to(x.device)
				x = self.dw[k](x)
				x = self.eca[k](x)
				fused[k] = self.proj[k](x)
		return fused
