"""
Evidential SegFormer wrapper (RGB-only, outdoor).

Wraps a HuggingFace `SegformerForSemanticSegmentation` (MiT-B0..B5 encoder +
all-MLP decode head) and replaces its final classifier conv with our
backbone-agnostic `EvidentialHead`. The encoder + decode-head feature pipeline
is reused unchanged so an ImageNet (`nvidia/mit-bX`) or Cityscapes
(`nvidia/segformer-bX-finetuned-cityscapes-*`) checkpoint initialises the
backbone.

This mirrors `evidential.dformerv2_evidential.EvidentialDFormerv2` but takes a
single RGB tensor (no depth) — the correct modality for RELLIS-3D / RUGD /
KITTI-360, which ship RGB(+LiDAR) but no dense aligned depth.

Why SegFormer: per the backbone survey it has measured good per-pixel
calibration on Cityscapes (ECE ~0.03-0.06), the strongest published
domain-shift robustness, and emits a clean dense C x H/4 x W/4 logit/feature
map so the Dirichlet head attaches with zero logit-recovery effort.

Normalisation contract: SegFormer pretrained weights expect ImageNet RGB
normalisation, mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225], RGB channel
order — NOT the Caffe-BGR normalisation EvSemMap's DeepLabV3 used. The dataset
loader and the ROS inference node MUST reproduce ImageNet-RGB.

References:
- Xie et al. NeurIPS 2021 (SegFormer)
- Sensoy et al. NeurIPS 2018 (vanilla EDL); Kim et al. IROS 2024 (EBS)
- Deng et al. arXiv:2410.00393 (R-EDL — recommended loss settings)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple

from .evidential_head import EvidentialHead


_INTERP_KEYS = ("evidence", "alpha", "p", "tau", "mu", "var", "prob", "logits")


class EvidentialSegFormer(nn.Module):
    """
    Args:
        seg_model:   a HF SegformerForSemanticSegmentation instance.
        num_classes: number of semantic classes for the evidential head.
        flexible:    F-EDL `(alpha, p, tau)` head if True; vanilla EDL if False.
        evidence:    alpha activation: 'softplus' (default, stable) | 'exp'
                     (E2-BKI exact) | 'relu'.
    """

    def __init__(
        self,
        seg_model: nn.Module,
        num_classes: int,
        flexible: bool = False,
        evidence: str = "softplus",
    ) -> None:
        super().__init__()
        self.seg = seg_model
        self.num_classes = num_classes

        in_ch = self._strip_classifier(seg_model.decode_head)
        self.evidential_head = EvidentialHead(
            in_channels=in_ch,
            num_classes=num_classes,
            evidence=evidence,
            flexible=flexible,
        )

    @staticmethod
    def _strip_classifier(decode_head: nn.Module) -> int:
        """Replace SegformerDecodeHead.classifier with Identity; return its in-channels."""
        if hasattr(decode_head, "classifier") and isinstance(
            decode_head.classifier, nn.Conv2d
        ):
            in_ch = decode_head.classifier.in_channels  # = config.decoder_hidden_size
            decode_head.classifier = nn.Identity()
            return in_ch
        raise AttributeError(
            "Could not find SegformerDecodeHead.classifier (expected a Conv2d)."
        )

    def forward(
        self,
        rgb: torch.Tensor,
        target_size: Optional[Tuple[int, int]] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            rgb:         [B, 3, H, W] ImageNet-normalised RGB.
            target_size: (Ht, Wt) to upsample outputs to. If None, the native
                         decoder resolution (H/4 x W/4) is kept.
        """
        # Mirror HF SegformerForSemanticSegmentation.forward up to the classifier.
        enc = self.seg.segformer(
            rgb, output_hidden_states=True, return_dict=True
        )
        encoder_hidden_states = enc.hidden_states
        decoder_feats = self.seg.decode_head(encoder_hidden_states)  # classifier=Identity

        out = self.evidential_head(decoder_feats)

        if target_size is not None:
            for k in _INTERP_KEYS:
                if k in out:
                    out[k] = F.interpolate(
                        out[k], size=target_size,
                        mode="bilinear", align_corners=False,
                    )
            out["uncertainty"] = F.interpolate(
                out["uncertainty"].unsqueeze(1),
                size=target_size, mode="bilinear", align_corners=False,
            ).squeeze(1)

        return out

    @torch.no_grad()
    def export_onnx(
        self,
        path: str,
        height: int = 540,
        width: int = 960,
        opset: int = 13,
        dynamic_batch: bool = False,
    ) -> None:
        self.eval()
        dummy_rgb = torch.zeros(1, 3, height, width)

        class _ExportWrap(nn.Module):
            def __init__(self, parent): super().__init__(); self.p = parent
            def forward(self, rgb):
                o = self.p(rgb, target_size=(height, width))
                return o["mu"], o["uncertainty"], o["alpha"]

        dyn_axes = None
        if dynamic_batch:
            dyn_axes = {n: {0: "B"} for n in ("rgb", "prob", "uncertainty", "alpha")}

        torch.onnx.export(
            _ExportWrap(self), (dummy_rgb,), path,
            input_names=["rgb"], output_names=["prob", "uncertainty", "alpha"],
            opset_version=opset, dynamic_axes=dyn_axes,
        )


# ---------------------------------------------------------------------------
# Convenience builder
# ---------------------------------------------------------------------------

# Default decoder hidden size per MiT variant (HF config.decoder_hidden_size).
_MIT_DECODER_DIM = {
    "b0": 256, "b1": 256, "b2": 768, "b3": 768, "b4": 768, "b5": 768,
}


def build_segformer_evidential(
    backbone: str = "nvidia/mit-b2",
    num_classes: int = 7,
    flexible: bool = False,
    evidence: str = "softplus",
    pretrained: bool = True,
) -> EvidentialSegFormer:
    """
    Build a SegFormer (MiT-Bx) + EDL head.

    Args:
        backbone:    HF id. ImageNet encoder: 'nvidia/mit-b0'..'nvidia/mit-b5'.
                     Cityscapes full model (better outdoor init):
                     'nvidia/segformer-b2-finetuned-cityscapes-1024-1024'.
        num_classes: output classes (7 off-road / 11 urban).
        flexible:    F-EDL head if True; vanilla EDL (E2-BKI/EBS) if False.
        evidence:    'softplus' (default) | 'exp' (E2-BKI exact) | 'relu'.
        pretrained:  load pretrained backbone weights from the hub.
    """
    try:
        from transformers import SegformerForSemanticSegmentation
    except ImportError as e:
        raise ImportError(
            "transformers is required for SegFormer. Install with "
            "`pip install transformers`."
        ) from e

    if pretrained:
        seg = SegformerForSemanticSegmentation.from_pretrained(
            backbone, num_labels=num_classes, ignore_mismatched_sizes=True,
        )
    else:
        from transformers import SegformerConfig
        cfg = SegformerConfig.from_pretrained(backbone, num_labels=num_classes)
        seg = SegformerForSemanticSegmentation(cfg)

    return EvidentialSegFormer(
        seg_model=seg, num_classes=num_classes,
        flexible=flexible, evidence=evidence,
    )
