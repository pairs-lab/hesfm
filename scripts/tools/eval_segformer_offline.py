#!/usr/bin/env python3
"""
Offline evaluation of a SegFormer + EDL checkpoint on RELLIS-3D annotated images.

Runs the SAME preprocessing / inference as scripts/segformer_evidential_node.py
(both use evidential/segformer_infer.py), so the numbers printed here certify
what the node publishes.

Protocols (--protocol):
    full     (default) the node's path: full 1920x1200 frame -> x --scale
             (0.5) -> network -> alpha/mu/u upsampled to full resolution ->
             scored against the full-resolution colour label PNG.
    trainer  the trainer's val protocol (datasets.rellis_offroad.RellisOffroad,
             is_train=False: PIL downscale by 2, centre-crop --crop) -- on the
             whole sequence this reproduces the checkpoint's stored val mIoU/ECE.

Metrics: mIoU, per-class IoU (unpaved is nan on RELLIS: no source class),
pixel Acc, ECE (15 equal-width bins, confidence = max mu, labelled pixels),
mean vacuity u = C/S (all pixels and labelled pixels), model fps (preprocess +
forward + upsample, CUDA-synchronised) and end-to-end fps.

--check-preprocess compares this pipeline's network input against the training
loader's tensor for the first frames (channel order / normalisation / resize).

Example:
    python scripts/tools/eval_segformer_offline.py \
        --checkpoint checkpoints/segformer_b2_rellis7/best.pth --seq 00004 \
        --max-images 150 --scale 0.5 --fp16
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

_SCRIPTS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

import numpy as np  # noqa: E402

from datasets.rellis_offroad import (  # noqa: E402
    _CORRUPTED, _RELLIS_ORGID2OFFROAD7, OFFROAD7_IGNORE_INDEX, OFFROAD7_NAMES,
    RELLIS_ORGID2COLOR, colormap_to_offroad7)

_RGB_SUBDIR = "pylon_camera_node"
_LBL_COLOR_SUBDIR = "pylon_camera_node_label_color"
_LBL_ID_SUBDIR = "pylon_camera_node_label_id"


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def list_frames(root: str, seq: str) -> List[Tuple[str, str, str, Optional[str]]]:
    """Sorted (key, jpg, colour_png, id_png|None) of the annotated frames of ``seq``."""
    img_dir = os.path.join(root, seq, _RGB_SUBDIR)
    lbl_dir = os.path.join(root, seq, _LBL_COLOR_SUBDIR)
    id_dir = os.path.join(root, seq, _LBL_ID_SUBDIR)
    if not (os.path.isdir(img_dir) and os.path.isdir(lbl_dir)):
        raise FileNotFoundError(f"missing {img_dir} or {lbl_dir}; check --data-root")
    keys = sorted(f[:-4] for f in os.listdir(lbl_dir)
                  if f.endswith(".png") and f[:-4] not in _CORRUPTED)
    out = []
    for k in keys:
        jpg = os.path.join(img_dir, k + ".jpg")
        if not os.path.exists(jpg):
            continue
        idp = os.path.join(id_dir, k + ".png")
        out.append((k, jpg, os.path.join(lbl_dir, k + ".png"),
                    idp if os.path.exists(idp) else None))
    return out


_ID_LUT = np.full(256, OFFROAD7_IGNORE_INDEX, dtype=np.int64)
for _oid, _tgt in _RELLIS_ORGID2OFFROAD7.items():
    _ID_LUT[_oid] = _tgt


# Packed-RGB lookup equal to datasets.rellis_offroad.colormap_to_offroad7 (which
# scans 20 full-image masks per frame); verified against it on the first frame.
_COLOR_LUT: Dict[int, int] = {}
for _oid, _rgb in RELLIS_ORGID2COLOR.items():
    _COLOR_LUT[(_rgb[0] << 16) | (_rgb[1] << 8) | _rgb[2]] = \
        _RELLIS_ORGID2OFFROAD7.get(_oid, OFFROAD7_IGNORE_INDEX)
_checked_color_lut = False


def gt_from_color(png: str) -> np.ndarray:
    global _checked_color_lut
    from PIL import Image
    ann = np.array(Image.open(png).convert("RGB"))
    packed = (ann[..., 0].astype(np.int64) << 16) | (ann[..., 1].astype(np.int64) << 8) \
        | ann[..., 2].astype(np.int64)
    uniq, inv = np.unique(packed, return_inverse=True)
    tgt = np.array([_COLOR_LUT.get(int(u), OFFROAD7_IGNORE_INDEX) for u in uniq],
                   dtype=np.int64)
    out = tgt[inv].reshape(ann.shape[:2])
    if not _checked_color_lut:
        ref = colormap_to_offroad7(ann)
        if not np.array_equal(ref, out):
            raise RuntimeError("fast colour LUT disagrees with colormap_to_offroad7")
        _checked_color_lut = True
    return out


def gt_from_id(png: str) -> np.ndarray:
    from PIL import Image
    ids = np.array(Image.open(png))
    if ids.ndim == 3:
        ids = ids[..., 0]
    return _ID_LUT[np.clip(ids.astype(np.int64), 0, 255)]


def read_rgb(jpg: str) -> np.ndarray:
    """Decode like the node sees it: cv2 (BGR) -> RGB uint8."""
    import cv2
    bgr = cv2.imread(jpg, cv2.IMREAD_COLOR)
    if bgr is None:
        raise IOError(f"cannot read {jpg}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


# --------------------------------------------------------------------------- #
# Metrics (same definitions as the trainer, vectorised on the GPU)
# --------------------------------------------------------------------------- #
class Meters:
    def __init__(self, num_classes: int, device, n_bins: int = 15,
                 ignore: int = OFFROAD7_IGNORE_INDEX) -> None:
        import torch
        self.C, self.ignore, self.n_bins = num_classes, ignore, n_bins
        self.cm = torch.zeros(num_classes * num_classes, dtype=torch.int64, device=device)
        self.conf_sum = torch.zeros(n_bins, dtype=torch.float64, device=device)
        self.acc_sum = torch.zeros(n_bins, dtype=torch.float64, device=device)
        self.count = torch.zeros(n_bins, dtype=torch.float64, device=device)
        self.unc_sum_all = 0.0
        self.unc_sum_lbl = 0.0
        self.n_all = 0
        self.n_lbl = 0

    def update(self, pred, conf, unc, gt) -> None:
        import torch
        k = (gt != self.ignore) & (gt >= 0) & (gt < self.C)
        g, p, c = gt[k], pred[k], conf[k].double()
        self.cm += torch.bincount(g * self.C + p, minlength=self.C * self.C)
        idx = torch.clamp((c * self.n_bins).long(), 0, self.n_bins - 1)
        correct = (p == g).double()
        self.conf_sum += torch.bincount(idx, weights=c, minlength=self.n_bins)
        self.acc_sum += torch.bincount(idx, weights=correct, minlength=self.n_bins)
        self.count += torch.bincount(idx, minlength=self.n_bins).double()
        self.unc_sum_all += float(unc.double().sum())
        self.n_all += int(unc.numel())
        self.unc_sum_lbl += float(unc[k].double().sum())
        self.n_lbl += int(k.sum())

    def results(self) -> Dict[str, object]:
        m = self.cm.view(self.C, self.C).double().cpu().numpy()
        tp = np.diag(m)
        denom = m.sum(1) + m.sum(0) - tp
        iou = np.where(denom > 0, tp / np.maximum(denom, 1e-9), np.nan)
        cnt = self.count.cpu().numpy()
        tot = cnt.sum()
        acc_b = np.where(cnt > 0, self.acc_sum.cpu().numpy() / np.maximum(cnt, 1), 0)
        conf_b = np.where(cnt > 0, self.conf_sum.cpu().numpy() / np.maximum(cnt, 1), 0)
        ece = float((cnt / max(tot, 1) * np.abs(acc_b - conf_b)).sum()) if tot else float("nan")
        has_gt = m.sum(1) > 0
        return {
            "miou": float(np.nanmean(iou)),
            # mean over classes that occur in the GT of the evaluated frames (drops
            # e.g. RELLIS' unpaved, which has no source class -- E2-BKI Table II)
            "miou_gt_classes": float(np.nanmean(iou[has_gt])) if has_gt.any() else float("nan"),
            "iou": [None if np.isnan(v) else float(v) for v in iou],
            "acc": float(tp.sum() / max(m.sum(), 1e-9)),
            "ece": ece,
            "mean_vacuity_all": self.unc_sum_all / max(self.n_all, 1),
            "mean_vacuity_labelled": self.unc_sum_lbl / max(self.n_lbl, 1),
            "labelled_pixels": int(self.n_lbl),
            "gt_pixels_per_class": [int(v) for v in m.sum(1)],
        }


# --------------------------------------------------------------------------- #
def check_preprocess(infer, frames, root: str, seq: str, crop: Tuple[int, int],
                     n: int = 3) -> Dict[str, float]:
    """Max |delta| between this pipeline's tensor and the training loader's."""
    import torch
    from PIL import Image
    import torchvision.transforms.functional as TF
    from datasets.rellis_offroad import _IMAGENET_MEAN, _IMAGENET_STD
    worst_norm, worst_resize = 0.0, 0.0
    saved_scale, saved_interp = infer.scale, infer.interp
    for _, jpg, _, _ in frames[:n]:
        pil = Image.open(jpg).convert("RGB")
        w, h = pil.size
        ds = pil.resize((int(w / 2.0), int(h / 2.0)), Image.BILINEAR)  # trainer ds_factor 2
        # (a) channel order + normalisation only: same downscaled crop on both sides
        ch, cw = crop
        top, left = (ds.size[1] - ch) // 2, (ds.size[0] - cw) // 2
        crop_img = ds.crop((left, top, left + cw, top + ch))
        ref = TF.normalize(TF.to_tensor(crop_img), _IMAGENET_MEAN, _IMAGENET_STD)
        infer.scale, infer.interp = 1.0, "area"
        mine = infer.preprocess(np.asarray(crop_img))[0].cpu()
        worst_norm = max(worst_norm, float((mine - ref).abs().max()))
        # (b) the full resize path at the node's scale/interp vs the trainer's PIL resize
        infer.scale, infer.interp = saved_scale, saved_interp
        ref_full = TF.normalize(TF.to_tensor(ds), _IMAGENET_MEAN, _IMAGENET_STD)
        mine_full = infer.preprocess(read_rgb(jpg))[0].cpu()
        if mine_full.shape == ref_full.shape:
            worst_resize = max(worst_resize, float((mine_full - ref_full).abs().mean()))
        else:
            worst_resize = float("nan")
    infer.scale, infer.interp = saved_scale, saved_interp
    return {"max_abs_norm_delta": worst_norm, "mean_abs_resize_delta": worst_resize}


def run_full(infer, frames, gt_source: str, want_alpha: bool = False):
    import torch
    meters = Meters(infer.num_classes, infer.device)
    t_model = 0.0
    t_start = time.time()
    net_input_hw = None
    for i, (key, jpg, cpng, ipng) in enumerate(frames):
        rgb = read_rgb(jpg)
        gt_np = gt_from_id(ipng) if (gt_source == "id" and ipng) else gt_from_color(cpng)
        if infer.device.type == "cuda":
            torch.cuda.synchronize(infer.device)
        t0 = time.perf_counter()
        x = infer.preprocess(rgb)
        net_input_hw = tuple(x.shape[-2:])
        o = infer.forward(x, out_size=rgb.shape[:2], want_alpha=want_alpha)
        if infer.device.type == "cuda":
            torch.cuda.synchronize(infer.device)
        t_model += time.perf_counter() - t0
        gt = torch.from_numpy(gt_np).to(infer.device)
        meters.update(o["label"], o["conf"], o["unc"], gt)
        if (i + 1) % 25 == 0 or i + 1 == len(frames):
            r = meters.results()
            print(f"  [{i + 1}/{len(frames)}] mIoU {r['miou']:.4f} Acc {r['acc']:.4f} "
                  f"ECE {r['ece']:.4f} | model {len(frames[:i + 1]) / t_model:.1f} fps",
                  flush=True)
    res = meters.results()
    res["fps_model"] = len(frames) / max(t_model, 1e-9)
    res["fps_end_to_end"] = len(frames) / max(time.time() - t_start, 1e-9)
    # net_input_hw comes from the last preprocessed tensor; with no frames there
    # is none (reading the loop variable raised NameError after a 10 s model load).
    res["net_input_hw"] = list(net_input_hw) if net_input_hw else None
    return res


def run_trainer_protocol(infer, root: str, seq: str, crop: Tuple[int, int],
                         max_images: Optional[int]):
    import torch
    from datasets.rellis_offroad import RellisOffroad
    ds = RellisOffroad(root, str(int(seq)), is_train=False, crop_size=crop,
                       ds_factor=2.0, partial=max_images, shuffle=False)
    meters = Meters(infer.num_classes, infer.device)
    t_model = 0.0
    t_start = time.time()
    for i in range(len(ds)):
        img_t, lbl_t = ds[i]
        x = img_t.unsqueeze(0).to(infer.device)
        if infer.device.type == "cuda":
            torch.cuda.synchronize(infer.device)
        t0 = time.perf_counter()
        o = infer.forward(x, out_size=tuple(lbl_t.shape[-2:]), want_alpha=False)
        if infer.device.type == "cuda":
            torch.cuda.synchronize(infer.device)
        t_model += time.perf_counter() - t0
        meters.update(o["label"], o["conf"], o["unc"], lbl_t.to(infer.device))
        if (i + 1) % 100 == 0 or i + 1 == len(ds):
            r = meters.results()
            print(f"  [{i + 1}/{len(ds)}] mIoU {r['miou']:.4f} Acc {r['acc']:.4f} "
                  f"ECE {r['ece']:.4f}", flush=True)
    res = meters.results()
    res["fps_model"] = len(ds) / max(t_model, 1e-9)
    res["fps_end_to_end"] = len(ds) / max(time.time() - t_start, 1e-9)
    res["net_input_hw"] = list(crop)
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data-root",
                    default=os.path.join(os.path.expanduser("~"), "hesfm_dataset",
                                         "Rellis-3D", "Rellis-3D"),
                    help="RELLIS-3D root containing 00000..00004/")
    ap.add_argument("--seq", default="00004")
    ap.add_argument("--max-images", type=int, default=None,
                    help="first N annotated frames (sorted) of the sequence")
    ap.add_argument("--stride", type=int, default=1, help="take every k-th frame")
    ap.add_argument("--scale", type=float, default=0.5, help="inference scale (node default 0.5)")
    ap.add_argument("--interp", choices=["area", "linear", "pil"], default="area")
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--protocol", choices=["full", "trainer"], default="full")
    ap.add_argument("--crop", type=int, nargs=2, default=[512, 512],
                    help="trainer-protocol centre crop (H W) at ds 2")
    ap.add_argument("--gt-source", choices=["color", "id"], default="color",
                    help="colour PNG via colormap_to_offroad7 (training GT) or ontology-id PNG")
    ap.add_argument("--check-preprocess", action="store_true")
    ap.add_argument("--hf-offline", action="store_true")
    ap.add_argument("--json", default=None, help="write results to this JSON file")
    args = ap.parse_args()

    if args.hf_offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from evidential.segformer_infer import SegFormerInfer

    infer = SegFormerInfer(args.checkpoint, device=args.device, fp16=args.fp16,
                           scale=args.scale, interp=args.interp,
                           local_only=args.hf_offline or None)
    print(f"== {infer.summary}")
    print(f"== device={infer.device} fp16={infer.fp16} scale={infer.scale} "
          f"interp={infer.interp} protocol={args.protocol} gt={args.gt_source}")
    names = infer.class_names if infer.class_names else OFFROAD7_NAMES
    if infer.num_classes != 7:
        print(f"WARNING: checkpoint has {infer.num_classes} classes; RELLIS GT is 7-class "
              f"off-road -- metrics will not be meaningful")

    root = os.path.expanduser(args.data_root)
    frames = list_frames(root, args.seq)
    if args.stride > 1:
        frames = frames[::args.stride]
    if args.max_images:
        frames = frames[:args.max_images]
    print(f"== seq {args.seq}: {len(frames)} annotated frames")
    if not frames:
        print(f"ERROR: no annotated frame with a matching {_RGB_SUBDIR}/*.jpg under "
              f"{os.path.join(root, args.seq)} (the image and label archives download "
              f"separately) -- check --data-root / --seq / --stride / --max-images",
              file=sys.stderr)
        return 2
    infer.warmup()

    extra: Dict[str, object] = {}
    if args.check_preprocess:
        extra["preprocess_check"] = check_preprocess(infer, frames, root, args.seq,
                                                     tuple(args.crop))
        print(f"== preprocess vs training loader: {extra['preprocess_check']}")

    if args.protocol == "trainer":
        res = run_trainer_protocol(infer, root, args.seq, tuple(args.crop), args.max_images)
    else:
        res = run_full(infer, frames, args.gt_source)
    res.update(extra)

    per_cls = ", ".join(f"{n}:{'nan' if v is None else f'{v:.3f}'}"
                        for n, v in zip(names, res["iou"]))
    n_gt = sum(1 for v in res["gt_pixels_per_class"] if v > 0)
    print(f"\n[eval] mIoU {res['miou']:.4f} | Acc {res['acc']:.4f} | ECE {res['ece']:.4f} "
          f"| vacuity(all) {res['mean_vacuity_all']:.4f} "
          f"| vacuity(labelled) {res['mean_vacuity_labelled']:.4f}")
    print(f"       mIoU over the {n_gt} classes present in GT: {res['miou_gt_classes']:.4f} "
          f"(trainer-style nanmean above counts predicted-but-absent classes as 0)")
    print(f"       IoU[{per_cls}]")
    hw = res.get("net_input_hw")
    print(f"       fps: model {res['fps_model']:.1f} | end-to-end {res['fps_end_to_end']:.1f} "
          f"| net input {'unknown' if not hw else f'{hw[1]}x{hw[0]}'} "
          f"| labelled px {res['labelled_pixels']}")
    stored = infer.ck.get("miou")
    if isinstance(stored, float):
        print(f"       checkpoint's stored val mIoU {stored:.4f} / ECE {infer.ck.get('ece'):.4f} "
              f"(trainer protocol on the full val split)")

    if args.json:
        res["args"] = vars(args)
        res["checkpoint_meta"] = {k: v for k, v in infer.ck.items() if k != "state_dict"}
        with open(os.path.expanduser(args.json), "w") as f:
            json.dump(res, f, indent=2)
        print(f"== wrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
