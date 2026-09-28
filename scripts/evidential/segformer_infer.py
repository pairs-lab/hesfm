"""
Shared SegFormer + EDL inference pipeline: preprocessing, forward, upsampling.

Single source of truth for BOTH the ROS node (``scripts/segformer_evidential_node.py``)
and the offline evaluator (``scripts/tools/eval_segformer_offline.py``), so the
evaluator's mIoU / ECE certify exactly the preprocessing the node runs.

Training contract reproduced here (``scripts/training/train_segformer_evidential.py``
with ``datasets/rellis_offroad.py``):

* RGB channel order; uint8 -> [0, 1] -> ImageNet mean/std normalisation.
* The 1920x1200 RELLIS frame was downscaled by ``ds_factor`` 2 (PIL bilinear,
  antialiased) before 512x512 crops. At inference the whole frame is run at
  ``scale`` (0.5 default) and ``alpha`` / ``mu`` / ``u`` are bilinearly upsampled
  (``align_corners=False``) to the input size -- the trainer's ``evaluate()``
  upsampled the same three tensors to the label size the same way.
* ``mu = alpha / S``, ``u = C / S`` (vanilla EDL); an F-EDL checkpoint goes
  through the same head (``mu = (alpha + tau p) / (S + tau)``, ``u = C/(S+tau)``).

Because mu, u and alpha are interpolated independently, mu == alpha/S holds
exactly only on the native grid (``forward(out_size=None)``); at the frame
resolution the gap is interpolation-sized (mean |delta| ~1e-3 on RELLIS).

``interp`` selects the downscale filter: ``area`` (cv2.INTER_AREA, default;
box filter, a few ms), ``linear`` (cv2.INTER_LINEAR) or ``pil`` (PIL bilinear
with antialiasing -- the exact training resize, slower). The evaluator's
``--check-preprocess`` reports the numeric gap to the training loader.
"""

from __future__ import annotations

import contextlib
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .ckpt_io import (IMAGENET_MEAN, IMAGENET_STD, build_model_from_checkpoint,
                      checkpoint_summary, load_checkpoint, palette_for)

_INTERPS = ("area", "linear", "pil")


def resize_rgb(rgb: np.ndarray, size_wh: Tuple[int, int], interp: str = "area") -> np.ndarray:
    """Resize an HxWx3 uint8 RGB image to ``(w, h)``. Upscaling is always bilinear."""
    w, h = int(size_wh[0]), int(size_wh[1])
    if (rgb.shape[1], rgb.shape[0]) == (w, h):
        return rgb
    if interp not in _INTERPS:
        raise ValueError(f"interp must be one of {_INTERPS}, got {interp!r}")
    if interp == "pil":
        from PIL import Image
        return np.asarray(Image.fromarray(rgb).resize((w, h), Image.BILINEAR))
    import cv2
    down = w < rgb.shape[1] or h < rgb.shape[0]
    flag = cv2.INTER_AREA if (interp == "area" and down) else cv2.INTER_LINEAR
    return cv2.resize(rgb, (w, h), interpolation=flag)


class SegFormerInfer:
    """Load a trainer checkpoint and run it on uint8 RGB frames.

    Args:
        checkpoint: path to ``best.pth`` / ``last.pth``.
        device:     torch device string; falls back to CPU if CUDA is unavailable.
        fp16:       run the forward pass under ``torch.autocast`` (CUDA only).
        scale:      network input = frame downscaled by this factor (training: 0.5).
        interp:     downscale filter, see module docstring.
        local_only: forbid hub access for unknown backbone ids (MiT-B0..B5 never
                    need it).
    """

    def __init__(self, checkpoint: str, device: str = "cuda:0", fp16: bool = False,
                 scale: float = 0.5, interp: str = "area",
                 local_only: Optional[bool] = None) -> None:
        self.ck = load_checkpoint(checkpoint)
        if device != "cpu" and not torch.cuda.is_available():
            print(f"[segformer_infer] CUDA unavailable, falling back to CPU "
                  f"(requested {device})")
            device = "cpu"
        self.device = torch.device(device)
        self.model = build_model_from_checkpoint(self.ck, device=str(self.device),
                                                 local_only=local_only)
        self.num_classes: int = int(self.ck["num_classes"])
        self.class_names = list(self.ck["class_names"])
        self.palette = np.asarray(palette_for(self.ck), dtype=np.uint8)  # [C,3] RGB
        self.fp16 = bool(fp16) and self.device.type == "cuda"
        self.scale = float(scale)
        if not (0.0 < self.scale <= 4.0):
            raise ValueError(f"scale must be in (0, 4], got {self.scale}")
        if interp not in _INTERPS:
            raise ValueError(f"interp must be one of {_INTERPS}, got {interp!r}")
        self.interp = interp
        self._mean = torch.tensor(IMAGENET_MEAN, device=self.device).view(1, 3, 1, 1)
        self._std = torch.tensor(IMAGENET_STD, device=self.device).view(1, 3, 1, 1)

    # ------------------------------------------------------------------ meta
    @property
    def summary(self) -> str:
        return checkpoint_summary(self.ck)

    def scaled_size(self, h: int, w: int) -> Tuple[int, int]:
        """(h, w) fed to the network for an h x w frame."""
        if self.scale == 1.0:
            return int(h), int(w)
        return max(32, int(round(h * self.scale))), max(32, int(round(w * self.scale)))

    # ------------------------------------------------------------ preprocess
    def preprocess(self, rgb_u8: np.ndarray) -> torch.Tensor:
        """HxWx3 uint8 RGB -> [1,3,h',w'] float32 ImageNet-normalised tensor on device."""
        if rgb_u8.ndim != 3 or rgb_u8.shape[2] != 3:
            raise ValueError(f"expected HxWx3 RGB uint8, got shape {rgb_u8.shape}")
        if rgb_u8.dtype != np.uint8:
            raise ValueError(f"expected uint8 RGB, got dtype {rgb_u8.dtype}")
        sh, sw = self.scaled_size(*rgb_u8.shape[:2])
        rgb_u8 = resize_rgb(rgb_u8, (sw, sh), self.interp)
        rgb_u8 = np.ascontiguousarray(rgb_u8)
        if not rgb_u8.flags.writeable:  # e.g. np.asarray(PIL.Image): torch wants writable
            rgb_u8 = rgb_u8.copy()
        x = torch.from_numpy(rgb_u8).to(self.device, non_blocking=True)
        x = x.permute(2, 0, 1).unsqueeze(0).float().div_(255.0)
        x = (x - self._mean) / self._std
        return x

    # --------------------------------------------------------------- forward
    @torch.inference_mode()
    def forward(self, x: torch.Tensor,
                out_size: Optional[Tuple[int, int]] = None,
                want_alpha: bool = True) -> Dict[str, torch.Tensor]:
        """Run the network on a preprocessed batch of 1.

        Returns float32 tensors on ``self.device``: ``mu`` [C,H,W], ``unc`` [H,W],
        ``label`` [H,W] (int64), ``conf`` [H,W] (max mu) and ``alpha`` [C,H,W]
        (None unless ``want_alpha``), all at ``out_size`` (default: input size).
        """
        if self.fp16:
            ctx = torch.autocast(device_type="cuda", dtype=torch.float16)
        else:
            ctx = contextlib.nullcontext()
        with ctx:
            out = self.model(x, target_size=None)  # native H/4 x W/4 of the scaled input
        mu = out["mu"].float()
        unc = out["uncertainty"].float().unsqueeze(1)
        alpha = out["alpha"].float() if want_alpha else None
        if out_size is not None and tuple(mu.shape[-2:]) != tuple(out_size):
            size = (int(out_size[0]), int(out_size[1]))
            mu = F.interpolate(mu, size=size, mode="bilinear", align_corners=False)
            unc = F.interpolate(unc, size=size, mode="bilinear", align_corners=False)
            if alpha is not None:
                alpha = F.interpolate(alpha, size=size, mode="bilinear", align_corners=False)
        conf, label = mu[0].max(dim=0)
        return {
            "mu": mu[0],
            "unc": unc[0, 0],
            "label": label,
            "conf": conf,
            "alpha": alpha[0] if alpha is not None else None,
        }

    def infer(self, rgb_u8: np.ndarray, want_alpha: bool = False) -> Dict[str, Any]:
        """Full pipeline on one HxWx3 uint8 RGB frame; outputs at the frame's size.

        Returns numpy arrays: ``label`` uint8 [H,W], ``mu`` float32 [C,H,W],
        ``unc`` float32 [H,W], ``alpha`` float32 [C,H,W] or None, plus the
        network input size ``scaled_hw``.
        """
        h, w = rgb_u8.shape[:2]
        x = self.preprocess(rgb_u8)
        o = self.forward(x, out_size=(h, w), want_alpha=want_alpha)
        return {
            "label": o["label"].to(torch.uint8).cpu().numpy(),
            "mu": o["mu"].cpu().numpy(),
            "unc": o["unc"].cpu().numpy(),
            "alpha": o["alpha"].cpu().numpy() if o["alpha"] is not None else None,
            "scaled_hw": tuple(x.shape[-2:]),
        }

    def colorize(self, label: np.ndarray) -> np.ndarray:
        """uint8 label map -> HxWx3 uint8 RGB using the checkpoint's palette."""
        return self.palette[np.asarray(label) % len(self.palette)]

    def warmup(self, h: int = 600, w: int = 960) -> None:
        """One dummy forward to load CUDA kernels before the first real frame."""
        dummy = np.zeros((h, w, 3), dtype=np.uint8)
        self.infer(dummy, want_alpha=False)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
