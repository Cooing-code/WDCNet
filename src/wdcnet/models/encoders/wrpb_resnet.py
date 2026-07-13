"""WRPB-based encoder with a ResNet-18-style stage layout."""
from __future__ import annotations

from typing import List, Optional

from torch import Tensor
from torch import nn

from ...api.base_encoder import BaseEncoder, StageFeatures
from ..components.wrpb import WRPB


class WRPBResNetEncoder(BaseEncoder):
	def __init__(
		self,
		in_channels: int = 1,
		base_channels: int = 16,
		blocks: List[int] | None = None,
		mwpt_kwargs: Optional[dict] = None,
		droppath_p: float = 0.0,
		use_se: bool = True,
		se_reduction: int = 16,
		stem_conv_stride: int = 2,
		maxpool_stride: int = 2,
		disable_maxpool: bool = False,
	) -> None:
		super().__init__()
		self.blocks = blocks or [2, 2, 2, 2]
		self.mwpt_kwargs = mwpt_kwargs or {}
		self.droppath_p = droppath_p
		self.use_se = use_se
		self.se_reduction = se_reduction

		stem_layers = [
			nn.Conv2d(in_channels, base_channels, kernel_size=7, stride=stem_conv_stride, padding=3, bias=False),
			nn.GroupNorm(num_groups=min(32, base_channels), num_channels=base_channels),
			nn.ReLU(inplace=True),
		]
		if not disable_maxpool:
			stem_layers.append(nn.MaxPool2d(kernel_size=3, stride=maxpool_stride, padding=1))
		self.stem = nn.Sequential(*stem_layers)

		widths = [base_channels * 4, base_channels * 8, base_channels * 16, base_channels * 32]

		self.out_channels_map = {
			"stage1": int(widths[0]),
			"stage2": int(widths[1]),
			"stage3": int(widths[2]),
			"stage4": int(widths[3]),
		}
		self.layer1 = self._make_layer(base_channels, widths[0], self.blocks[0], stride=1)
		self.layer2 = self._make_layer(widths[0], widths[1], self.blocks[1], stride=2)
		self.layer3 = self._make_layer(widths[1], widths[2], self.blocks[2], stride=2)
		self.layer4 = self._make_layer(widths[2], widths[3], self.blocks[3], stride=2)

	def _make_layer(self, in_ch: int, out_ch: int, num_blocks: int, stride: int) -> nn.Sequential:
		layers: List[nn.Module] = []
		layers.append(WRPB(
			in_ch, out_ch, stride=stride, 
			mwpt_kwargs=self.mwpt_kwargs,
			droppath_p=self.droppath_p,
			use_se=self.use_se,
			se_reduction=self.se_reduction,
		))
		for _ in range(1, num_blocks):
			layers.append(WRPB(
				out_ch, out_ch, stride=1, 
				mwpt_kwargs=self.mwpt_kwargs,
				droppath_p=self.droppath_p,
				use_se=self.use_se,
				se_reduction=self.se_reduction,
			))
		return nn.Sequential(*layers)

	def forward(self, x: Tensor) -> StageFeatures:  # type: ignore[override]
		x = self.stem(x)
		s1 = self.layer1(x)
		s2 = self.layer2(s1)
		s3 = self.layer3(s2)
		s4 = self.layer4(s3)
		return {"stage1": s1, "stage2": s2, "stage3": s3, "stage4": s4}

