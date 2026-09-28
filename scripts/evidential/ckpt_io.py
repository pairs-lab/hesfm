"""
Checkpoint I/O for the evidential segmentation models (SegFormer + EDL).

Portability problems handled here so every consumer (ROS node, offline
evaluator, benchmark precompute) loads checkpoints the same way:

1. **NumPy-2 pickles on a NumPy-1 interpreter.** Checkpoints written by the
   trainer on a NumPy >= 2 machine pickle scalars under ``numpy._core``.
   ROS Noetic (Python 3.8, cv_bridge built against NumPy 1.x) cannot upgrade
   NumPy, so ``load_checkpoint`` installs an import alias before ``torch.load``.
2. **Architecture from metadata.** The trainer stores ``backbone``,
   ``num_classes``, ``edl_mode`` and ``evidence``; ``build_model_from_checkpoint``
   rebuilds exactly that model (no hub weights) and loads the state dict.
3. **transformers naming drift.** transformers >= 5 renamed the MiT encoder
   modules (``segformer.stages.N.blocks.M.attention.q_proj``) while 4.x uses
   ``segformer.encoder.block.N.M.attention.self.query``. The tensors are
   identical; ``remap_state_dict_keys`` translates in whichever direction the
   installed library needs, so a checkpoint trained on either side loads.
4. **No hub access at runtime.** ``segformer_config_for`` builds the
   MiT-B0..B5 configs from a local table (only ``depths``, ``hidden_sizes`` and
   ``decoder_hidden_size`` differ from ``SegformerConfig()`` defaults), so the
   shipped checkpoints load with no network and no HF cache. Only an unknown
   backbone id falls back to ``SegformerConfig.from_pretrained``.

Checkpoint dict contract (see scripts/training/train_segformer_evidential.py):
    state_dict, epoch, num_classes, class_names, dataset, backbone,
    edl_mode ("vanilla"|"flexible"), evidence ("softplus"|"exp"|"relu"),
    miou, ece, normalization ("imagenet_rgb")
"""

from __future__ import annotations

import os
import re
import sys
from typing import Any, Dict, Iterable, List, Optional, Tuple

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# MiT variants: the only fields that differ from SegformerConfig() defaults.
# (Verified against nvidia/mit-b2's hub config: depths / hidden_sizes /
#  decoder_hidden_size are the sole architectural non-defaults.)
_MIT_LOCAL_CONFIGS: Dict[str, Dict[str, Any]] = {
    "mit-b0": dict(depths=[2, 2, 2, 2], hidden_sizes=[32, 64, 160, 256], decoder_hidden_size=256),
    "mit-b1": dict(depths=[2, 2, 2, 2], hidden_sizes=[64, 128, 320, 512], decoder_hidden_size=256),
    "mit-b2": dict(depths=[3, 4, 6, 3], hidden_sizes=[64, 128, 320, 512], decoder_hidden_size=768),
    "mit-b3": dict(depths=[3, 4, 18, 3], hidden_sizes=[64, 128, 320, 512], decoder_hidden_size=768),
    "mit-b4": dict(depths=[3, 8, 27, 3], hidden_sizes=[64, 128, 320, 512], decoder_hidden_size=768),
    "mit-b5": dict(depths=[3, 6, 40, 3], hidden_sizes=[64, 128, 320, 512], decoder_hidden_size=768),
}

# transformers >= 5  ->  transformers 4.x module names (applied in order).
_V5_TO_V4: List[Tuple[str, str]] = [
    (r"(segformer\.)stages\.(\d+)\.patch_embeddings\.", r"\1encoder.patch_embeddings.\2."),
    (r"(segformer\.)stages\.(\d+)\.blocks\.(\d+)\.", r"\1encoder.block.\2.\3."),
    (r"(segformer\.)stages\.(\d+)\.layer_norm\.", r"\1encoder.layer_norm.\2."),
    (r"\.layernorm_before\.", ".layer_norm_1."),
    (r"\.layernorm_after\.", ".layer_norm_2."),
    (r"\.attention\.q_proj\.", ".attention.self.query."),
    (r"\.attention\.k_proj\.", ".attention.self.key."),
    (r"\.attention\.v_proj\.", ".attention.self.value."),
    (r"\.attention\.o_proj\.", ".attention.output.dense."),
    (r"\.attention\.sequence_reduction\.sequence_reduction\.", ".attention.self.sr."),
    (r"\.attention\.sequence_reduction\.layer_norm\.", ".attention.self.layer_norm."),
    (r"\.mlp\.fc1\.", ".mlp.dense1."),
    (r"\.mlp\.fc2\.", ".mlp.dense2."),
    (r"(decode_head\.)linear_projections\.", r"\1linear_c."),
]
# transformers 4.x  ->  transformers >= 5 (exact inverse).
_V4_TO_V5: List[Tuple[str, str]] = [
    (r"(segformer\.)encoder\.patch_embeddings\.(\d+)\.", r"\1stages.\2.patch_embeddings."),
    (r"(segformer\.)encoder\.block\.(\d+)\.(\d+)\.", r"\1stages.\2.blocks.\3."),
    (r"(segformer\.)encoder\.layer_norm\.(\d+)\.", r"\1stages.\2.layer_norm."),
    (r"\.layer_norm_1\.", ".layernorm_before."),
    (r"\.layer_norm_2\.", ".layernorm_after."),
    (r"\.attention\.self\.query\.", ".attention.q_proj."),
    (r"\.attention\.self\.key\.", ".attention.k_proj."),
    (r"\.attention\.self\.value\.", ".attention.v_proj."),
    (r"\.attention\.output\.dense\.", ".attention.o_proj."),
    (r"\.attention\.self\.sr\.", ".attention.sequence_reduction.sequence_reduction."),
    (r"\.attention\.self\.layer_norm\.", ".attention.sequence_reduction.layer_norm."),
    (r"\.mlp\.dense1\.", ".mlp.fc1."),
    (r"\.mlp\.dense2\.", ".mlp.fc2."),
    (r"(decode_head\.)linear_c\.", r"\1linear_projections."),
]


def _install_numpy_core_alias() -> None:
    """Make ``numpy._core.*`` importable on NumPy 1.x (no-op on NumPy 2)."""
    import numpy as np

    if hasattr(np, "_core") or "numpy._core" in sys.modules:
        return
    import numpy.core as core  # noqa: F401

    sys.modules["numpy._core"] = core
    for sub in ("multiarray", "numeric", "umath", "_multiarray_umath",
                "fromnumeric", "_dtype", "numerictypes"):
        try:
            mod = __import__("numpy.core." + sub, fromlist=[sub])
        except ImportError:
            continue
        sys.modules.setdefault("numpy._core." + sub, mod)


def load_checkpoint(path: str, map_location: Any = "cpu") -> Dict[str, Any]:
    """Load a trainer checkpoint dict; normalises metadata to plain Python types."""
    import torch

    _install_numpy_core_alias()
    path = os.path.expanduser(path)
    ck = torch.load(path, map_location=map_location, weights_only=False)
    if not isinstance(ck, dict) or "state_dict" not in ck:
        raise ValueError(
            f"{path}: not a HESFM evidential checkpoint (missing 'state_dict')")
    for k in ("miou", "ece"):
        if k in ck and ck[k] is not None:
            ck[k] = float(ck[k])
    if "epoch" in ck and ck["epoch"] is not None:
        ck["epoch"] = int(ck["epoch"])
    ck.setdefault("backbone", "nvidia/mit-b2")
    ck.setdefault("edl_mode", "vanilla")
    ck.setdefault("evidence", "softplus")
    ck.setdefault("normalization", "imagenet_rgb")
    ck.setdefault("dataset", "unknown")
    ck["num_classes"] = int(ck["num_classes"])
    ck["class_names"] = [str(c) for c in ck.get("class_names", [])] or \
        [f"class_{i}" for i in range(ck["num_classes"])]
    return ck


def checkpoint_summary(ck: Dict[str, Any]) -> str:
    """One-line human-readable description (for node/evaluator start-up logs)."""
    miou = ck.get("miou")
    ece = ck.get("ece")
    miou_s = f"{miou:.4f}" if isinstance(miou, float) else str(miou)
    ece_s = f"{ece:.4f}" if isinstance(ece, float) else str(ece)
    return (f"SegFormer+EDL | backbone={ck.get('backbone')} | dataset={ck.get('dataset')} "
            f"| classes={ck['num_classes']} [{', '.join(ck['class_names'])}] "
            f"| edl_mode={ck.get('edl_mode')} | evidence={ck.get('evidence')} "
            f"| epoch={ck.get('epoch')} | val mIoU={miou_s} ECE={ece_s} "
            f"| normalization={ck.get('normalization')}")


def mit_variant(backbone: str) -> Optional[str]:
    """'nvidia/mit-b2' / 'nvidia/segformer-b2-finetuned-...' -> 'mit-b2' (None if unknown)."""
    m = re.search(r"(?:mit|segformer)[-_]?b(\d)", str(backbone).lower())
    if m and f"mit-b{m.group(1)}" in _MIT_LOCAL_CONFIGS:
        return f"mit-b{m.group(1)}"
    return None


def segformer_config_for(backbone: str, num_classes: int,
                         local_only: Optional[bool] = None):
    """SegformerConfig for ``backbone`` without touching the hub for MiT-B0..B5.

    ``local_only`` only matters for unknown backbone ids (hub fallback); True
    forbids network access (cache only).
    """
    from transformers import SegformerConfig

    variant = mit_variant(backbone)
    if variant is not None:
        return SegformerConfig(num_labels=int(num_classes), **_MIT_LOCAL_CONFIGS[variant])
    kwargs: Dict[str, Any] = {"num_labels": int(num_classes)}
    if local_only is not None:
        kwargs["local_files_only"] = bool(local_only)
    return SegformerConfig.from_pretrained(backbone, **kwargs)


def _naming_of(keys: Iterable[str]) -> str:
    for k in keys:
        if "segformer.stages." in k:
            return "v5"
        if "segformer.encoder." in k:
            return "v4"
    return "unknown"


def remap_state_dict_keys(state_dict: Dict[str, Any],
                          model_keys: Iterable[str]) -> Tuple[Dict[str, Any], str, str]:
    """Translate SegFormer tensor names between transformers 4.x and >= 5.

    Returns ``(remapped_state_dict, source_naming, target_naming)``; a no-op
    copy when both sides already agree (or neither is recognised).
    """
    src = _naming_of(state_dict.keys())
    dst = _naming_of(model_keys)
    if src == dst or "unknown" in (src, dst):
        return dict(state_dict), src, dst
    rules = _V5_TO_V4 if (src, dst) == ("v5", "v4") else _V4_TO_V5
    out: Dict[str, Any] = {}
    for k, v in state_dict.items():
        nk = k
        for pat, rep in rules:
            nk = re.sub(pat, rep, nk)
        out[nk] = v
    return out, src, dst


def build_model_from_checkpoint(ck: Dict[str, Any], device: str = "cuda:0",
                                strict: bool = True,
                                local_only: Optional[bool] = None):
    """Rebuild the EvidentialSegFormer described by ``ck`` and load its weights.

    Returns the model in eval mode on ``device``. State-dict keys are remapped
    across transformers naming versions automatically.
    """
    from transformers import SegformerForSemanticSegmentation
    from .segformer_evidential import EvidentialSegFormer

    cfg = segformer_config_for(ck["backbone"], ck["num_classes"], local_only)
    seg = SegformerForSemanticSegmentation(cfg)
    model = EvidentialSegFormer(
        seg_model=seg,
        num_classes=ck["num_classes"],
        flexible=(ck.get("edl_mode") == "flexible"),
        evidence=ck.get("evidence", "softplus"),
    )
    sd, src, dst = remap_state_dict_keys(ck["state_dict"], model.state_dict().keys())
    if src != dst:
        print(f"[ckpt_io] state_dict naming {src} -> {dst} (transformers version drift), "
              f"{len(sd)} tensors remapped", file=sys.stderr)
    result = model.load_state_dict(sd, strict=strict)
    if not strict and (result.missing_keys or result.unexpected_keys):
        print(f"[ckpt_io] load_state_dict: missing={len(result.missing_keys)} "
              f"unexpected={len(result.unexpected_keys)}", file=sys.stderr)
    model.to(device).eval()
    return model


def palette_for(ck: Dict[str, Any]) -> List[Tuple[int, int, int]]:
    """RGB palette matching the checkpoint's class set (len == num_classes)."""
    ds = str(ck.get("dataset", "")).lower()
    n = ck["num_classes"]
    if n == 7 and ds in ("rellis", "rugd", "rellis_rugd", "offroad"):
        from datasets.rellis_offroad import OFFROAD7_PALETTE
        return [tuple(int(v) for v in c) for c in OFFROAD7_PALETTE]
    if n == 37 and ds.startswith("sun"):
        try:
            from datasets.sunrgbd_indoor import SUNRGBD37_PALETTE  # type: ignore
            return [tuple(int(v) for v in c) for c in SUNRGBD37_PALETTE]
        except (ImportError, AttributeError):
            pass
    # Deterministic fallback palette (golden-angle hue walk).
    import colorsys
    pal = []
    for i in range(n):
        h = (i * 0.618033988749895) % 1.0
        r, g, b = colorsys.hsv_to_rgb(h, 0.65, 0.95)
        pal.append((int(r * 255), int(g * 255), int(b * 255)))
    return pal
