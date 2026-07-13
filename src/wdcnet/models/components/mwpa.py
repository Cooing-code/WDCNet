"""Multi-scale Wavelet Pooling Attention (MWPA)."""
from __future__ import annotations

from typing import Iterable, Optional

import torch
from torch import nn, Tensor


def _same_avgpool(kernel_size: int) -> nn.AvgPool2d:
	return nn.AvgPool2d(kernel_size, stride=1, padding=kernel_size // 2, count_include_pad=False)


class _WaveletEnhance(nn.Module):
	"""Differentiable DWT/IDWT-based enhancement using pytorch_wavelets."""

	def __init__(self, channels: int, wave: str = "haar") -> None:
		super().__init__()
		self.wave = wave
		try:
			from pytorch_wavelets import DWTForward, DWTInverse  # type: ignore
		except Exception as e:  # pragma: no cover
			raise RuntimeError(
				"pytorch_wavelets is required for wavelet-enhanced MWPA. Please install 'pytorch_wavelets'."
			) from e
		self.dwt = DWTForward(J=1, mode="symmetric", wave=wave)
		self.idwt = DWTInverse(wave=wave, mode="symmetric")
		# light depthwise convs to modulate low/high bands
		self.conv_l = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False)
		self.conv_h = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False)

	def forward(self, x: Tensor) -> Tensor:
		yl, yh_list = self.dwt(x)  # yl: low, yh_list[0]: [B,C,3,H/2,W/2]
		yh = yh_list[0]
		# split high subbands along subband dim (assumed dim=2)
		ylh, yhl, yhh = yh[:, :, 0, :, :], yh[:, :, 1, :, :], yh[:, :, 2, :, :]
		yl_mod = self.conv_l(yl)
		# modulate highs independently then stack back
		ylh = self.conv_h(ylh)
		yhl = self.conv_h(yhl)
		yhh = self.conv_h(yhh)
		yh_mod = torch.stack([ylh, yhl, yhh], dim=2)
		y = self.idwt((yl_mod, [yh_mod]))
		# crop-back in case of odd sizes
		return y[..., : x.shape[-2], : x.shape[-1]]


class MWPA(nn.Module):
	def __init__(
		self,
		channels: int,
		pool_kernels: Iterable[int] = (3, 5, 7),
		use_wavelet: bool = True,
		wave: str = "haar",
	) -> None:
		super().__init__()
		self.use_wavelet = use_wavelet
		self.enhance = _WaveletEnhance(channels, wave=wave) if use_wavelet else nn.Identity()
		self.pools = nn.ModuleList([_same_avgpool(k) for k in pool_kernels])
		self.recalib = nn.Conv2d(channels, channels, kernel_size=1, bias=False)

	def forward(self, x: Tensor) -> Tensor:
		x_enh = self.enhance(x)
		pooled = [p(x_enh) for p in self.pools]
		# element-wise mean per spec
		att = torch.stack(pooled, dim=0).mean(dim=0)
		att = self.recalib(att)
		return att
