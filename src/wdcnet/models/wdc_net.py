"""WDC-Net assembly: multi-stream encoders, fusion, and classification head."""
from __future__ import annotations

from typing import Dict, Iterable, Optional
import inspect

import torch
from torch import Tensor, nn

from ..api.base_model import BaseModel
from ..api.base_encoder import BaseEncoder, StageFeatures
from ..api.base_fusion import BaseFusion
from .fusion.pyramid_fusion import PyramidFusion, SimpleConcatFusion
from ..utils.config import get_pyramid_out_channels, load_yaml
from .encoders.resnet import BasicResNetEncoder
from .encoders.wrpb_resnet import WRPBResNetEncoder


class ClassificationHead(nn.Module):
	def __init__(self, in_channels: int, num_classes: int, dropout_p: float = 0.0) -> None:
		"""Classification head with optional dropout.
		
		Args:
			in_channels: Number of input channels
			num_classes: Number of output classes
			dropout_p: Dropout probability (0.0 means no dropout)
		"""
		super().__init__()
		self.pool = nn.AdaptiveAvgPool2d((1, 1))
		self.dropout = nn.Dropout(dropout_p) if dropout_p > 0.0 else nn.Identity()
		self.fc = nn.Linear(in_channels, num_classes)

	def forward(self, x: Tensor) -> Tensor:
		x = self.pool(x)
		x = torch.flatten(x, 1)
		x = self.dropout(x)
		return self.fc(x)


class WDCNet(BaseModel):
	"""Minimal WDC-Net for classification.

	Args:
		in_channels: channels per input stream (default 1)
		num_classes: number of classes
		use_multi_stream: enable low/raw/high parallel encoders
		streams: which streams to expect (subset of {'low','raw','high'})
		encoder_cls: encoder class to instantiate for each stream
		fusion: fusion module; if None, raw branch is used as default
		shared_encoder: if True and multi-stream, share the same encoder weights
		head_in_stage: which stage to feed into classifier ('stage4' by default)
	"""

	def __init__(
		self,
		in_channels: int = 1,
		num_classes: int = 2,
		use_multi_stream: bool = True,
		streams: Iterable[str] = ("low", "raw", "high"),
		encoder_cls: type[BaseEncoder] = BasicResNetEncoder,
		encoder_cfg: Optional[Dict] = None,
		fusion: Optional[BaseFusion] = None,
		shared_encoder: bool = False,
		head_in_stage: str = "stage4",
		head_from_raw_only: bool = False,
		head_dropout: float = 0.0,
	) -> None:
		super().__init__()
		self.use_multi_stream = use_multi_stream
		self.streams = tuple(streams)
		self.fusion = fusion
		self.head_in_stage = head_in_stage
		self.head_from_raw_only = bool(head_from_raw_only)
		
		reserved = {"config_path", "block"}
		allowed_params = set(inspect.signature(encoder_cls.__init__).parameters.keys())
		encoder_kwargs = {"in_channels": in_channels}
		if encoder_cfg and isinstance(encoder_cfg, dict):
			for k, v in encoder_cfg.items():
				if k in reserved or k == "wrpb":
					continue
				if k in allowed_params:
					encoder_kwargs[k] = v
			if issubclass(encoder_cls, WRPBResNetEncoder):
				wrpb_cfg = encoder_cfg.get("wrpb")
				if isinstance(wrpb_cfg, dict):
					for k, v in wrpb_cfg.items():
						if k in allowed_params:
							encoder_kwargs[k] = v

		use_differential_downsampling = bool(encoder_cfg.get("use_differential_downsampling", False)) if encoder_cfg else False

		if self.use_multi_stream:
			if shared_encoder:
				encoder = encoder_cls(**encoder_kwargs)
				self.encoders = nn.ModuleDict({s: encoder for s in self.streams})
			else:
				enc_dict = {}
				for s in self.streams:
					kw = dict(encoder_kwargs)
					if use_differential_downsampling and s in ("low", "high") and "disable_maxpool" in allowed_params:
						kw["disable_maxpool"] = True
					enc_dict[s] = encoder_cls(**kw)
				self.encoders = nn.ModuleDict(enc_dict)
		else:
			self.encoders = nn.ModuleDict({"raw": encoder_cls(**encoder_kwargs)})

		enc0 = self.encoders["raw"] if "raw" in self.encoders else next(iter(self.encoders.values()))
		enc_ch_map = getattr(enc0, "out_channels_map", None)
		enc_stage_ch = None
		if isinstance(enc_ch_map, dict) and self.head_in_stage in enc_ch_map:
			enc_stage_ch = int(enc_ch_map[self.head_in_stage])

		if self.head_from_raw_only:
			head_in_ch = enc_stage_ch if enc_stage_ch is not None else 512
			self.head = ClassificationHead(head_in_ch, num_classes, dropout_p=head_dropout)
			self.head_low = ClassificationHead(head_in_ch, num_classes, dropout_p=head_dropout)
			self.head_high = ClassificationHead(head_in_ch, num_classes, dropout_p=head_dropout)
		else:
			head_in_ch = 512
			used_fusion_map = False
			if self.fusion is not None:
				out_map = getattr(self.fusion, "out_channels", None)
				if isinstance(out_map, dict) and self.head_in_stage in out_map:
					head_in_ch = int(out_map[self.head_in_stage])
					used_fusion_map = True
			if not used_fusion_map and enc_stage_ch is not None:
				head_in_ch = enc_stage_ch
			
			if self.fusion is not None:
				fusion_out_map = getattr(self.fusion, "out_channels", None)
				if isinstance(fusion_out_map, dict) and self.head_in_stage in fusion_out_map:
					actual_fusion_ch = int(fusion_out_map[self.head_in_stage])
					if actual_fusion_ch != head_in_ch:
						raise ValueError(
							f"Fusion output channels ({actual_fusion_ch}) at '{self.head_in_stage}' "
							f"do not match head input channels ({head_in_ch}). "
							f"Fix your fusion config to ensure out_channels['{self.head_in_stage}'] == {head_in_ch}."
						)
			
			self.head = ClassificationHead(head_in_ch, num_classes, dropout_p=head_dropout)

	def _encode_stream(self, x: Tensor, stream: str) -> StageFeatures:
		return self.encoders[stream](x)

	def forward(self, inputs: Dict[str, Tensor] | Tensor) -> Dict[str, Tensor]:
		if isinstance(inputs, torch.Tensor):
			inputs = {"raw": inputs}

		present_streams = [s for s in self.streams if s in inputs]
		if not present_streams:
			raise ValueError(f"No expected streams found in inputs: {list(inputs.keys())}")

		feats_per_stream: Dict[str, StageFeatures] = {}
		for s in present_streams:
			feats_per_stream[s] = self._encode_stream(inputs[s], s)

		if self.head_from_raw_only:
			aux: Dict[str, Tensor] = {}
			if "low" in feats_per_stream and self.head_in_stage in feats_per_stream["low"]:
				aux["low"] = self.head_low(feats_per_stream["low"][self.head_in_stage])
			if "high" in feats_per_stream and self.head_in_stage in feats_per_stream["high"]:
				aux["high"] = self.head_high(feats_per_stream["high"][self.head_in_stage])
			if "raw" not in feats_per_stream:
				return {"feats": feats_per_stream, "aux_logits": aux}
			raw_feats = feats_per_stream["raw"]
			if self.head_in_stage not in raw_feats:
				raise KeyError(f"Head stage '{self.head_in_stage}' not in raw features: {list(raw_feats.keys())}")
			main_logits = self.head(raw_feats[self.head_in_stage])
			return {"logits": main_logits, "feats": feats_per_stream, "aux_logits": aux}
		else:
			if self.use_multi_stream and self.fusion is not None and len(present_streams) >= 1:
				feats_fused = self.fusion(
					feats_per_stream.get("low"),
					feats_per_stream.get("raw"),
					feats_per_stream.get("high"),
				)
			else:
				feats_fused = feats_per_stream.get("raw") or feats_per_stream[present_streams[0]]
			
			if self.head_in_stage not in feats_fused:
				raise KeyError(f"Head stage '{self.head_in_stage}' not in features: {list(feats_fused.keys())}")
			
			x = feats_fused[self.head_in_stage]
			
			expected_ch = int(self.head.fc.in_features)
			if x.shape[1] != expected_ch:
				raise RuntimeError(
					f"Feature channels ({x.shape[1]}) at '{self.head_in_stage}' do not match "
					f"head input channels ({expected_ch}). This indicates a configuration error. "
					f"Ensure fusion/encoder output channels align with head input."
				)
			
			logits = self.head(x)
			return {"logits": logits, "feats": feats_fused}


def build_wdcnet_from_configs(
	model_cfg: Dict,
	fusion_cfg: Optional[Dict] = None,
	encoder_cls: type[BaseEncoder] = BasicResNetEncoder,
	encoder_cfg: Optional[Dict] = None,
) -> WDCNet:
	"""Factory to build WDCNet using simple dict configs.

	model_cfg keys:
	- use_multi_stream: bool
	- streams: list of str in {low, raw, high}
	- shared_encoder: bool
	- head_in_stage: str
	- head_dropout: float

	fusion_cfg keys (PyramidFusion):
	- out_channels: mapping per stage
	- num_heads: int (default 4)
	- use_layernorm: bool
	"""
	use_multi_stream = bool(model_cfg.get("use_multi_stream", True))
	streams = tuple(model_cfg.get("streams", ("low", "raw", "high")))
	shared_encoder = bool(model_cfg.get("shared_encoder", False))
	head_in_stage = str(model_cfg.get("head_in_stage", "stage4"))
	head_from_raw_only = bool(model_cfg.get("head_from_raw_only", False))
	head_dropout = float(model_cfg.get("head_dropout", 0.0))

	fusion_mod: Optional[BaseFusion] = None
	if fusion_cfg is not None:
		cfg_source = fusion_cfg
		if isinstance(fusion_cfg, dict) and fusion_cfg.get("config_path"):
			try:
				base = load_yaml(fusion_cfg["config_path"])
				if isinstance(base, dict):
					cfg_source = base
			except Exception:
				raise

		out_map = get_pyramid_out_channels(cfg_source)
		heads = int(cfg_source.get("num_heads", 4))
		attn_stages = cfg_source.get("attention_stages")
		if out_map:
			fusion_mod = PyramidFusion(out_channels=out_map, heads=heads, attention_stages=attn_stages)
		else:
			fusion_mod = SimpleConcatFusion(out_channels={})

	return WDCNet(
		in_channels=int(model_cfg.get("in_channels", 1)),
		num_classes=int(model_cfg.get("num_classes", 2)),
		use_multi_stream=use_multi_stream,
		streams=streams,
		encoder_cls=encoder_cls,
		encoder_cfg=encoder_cfg,
		fusion=fusion_mod,
		shared_encoder=shared_encoder,
		head_in_stage=head_in_stage,
		head_from_raw_only=head_from_raw_only,
		head_dropout=head_dropout,
	)
