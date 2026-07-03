#!/usr/bin/env python3
"""
Train SegFormer (MiT-Bx) + EDL head for outdoor semantic mapping (RGB-only).

Recommended front-end for HESFM's evidential BKI map (see the backbone survey:
SegFormer wins on per-pixel calibration + domain-shift robustness while keeping
E2-BKI's exact EDL formulation). Reuses the backbone-agnostic EvidentialHead and
FEDLSegLoss already in scripts/evidential/.

Example (RELLIS-3D off-road, E2-BKI-style vanilla EDL, fold-4 holdout):

    python scripts/training/train_segformer_evidential.py \
        --data-root /data/Rellis-3D \
        --backbone nvidia/mit-b2 --num-classes 7 \
        --split-train -4 --split-val 4 \
        --epochs 15 --batch-size 8 --lr 6e-5 \
        --edl-mode vanilla --evidence softplus --edl-form log \
        --kl-max 0.5 --anneal-frac 0.5 --amp \
        --out-dir checkpoints/segformer_b2_offroad7

Outputs a checkpoint dict {state_dict, num_classes, class_names, backbone, ...}
re-keyable straight into the HESFM RGB inference node.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

# Make scripts/ importable whether run as a module or a file.
_SCRIPTS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

from evidential.segformer_evidential import build_segformer_evidential  # noqa: E402
from evidential.fedl_loss import FEDLSegLoss  # noqa: E402
from datasets.rellis_offroad import RellisOffroad  # noqa: E402
from datasets.rugd_offroad import RugdOffroad  # noqa: E402
from datasets.sunrgbd_indoor import SunRgbdIndoor  # noqa: E402


def build_datasets(args, crop):
    """Return (train_set, val_set, num_classes, class_names, ignore_index)."""
    if args.dataset == "rellis":
        tr = RellisOffroad(args.data_root, args.split_train, is_train=True,
                           crop_size=crop, ds_factor=args.ds_factor)
        va = RellisOffroad(args.data_root, args.split_val, is_train=False,
                           crop_size=crop, ds_factor=args.ds_factor,
                           partial=args.partial_val, shuffle=False)
        meta = RellisOffroad
    elif args.dataset == "rugd":
        tr = RugdOffroad(args.data_root, "train", is_train=True, crop_size=crop)
        va = RugdOffroad(args.data_root, "val", is_train=False, crop_size=crop,
                         partial=args.partial_val, shuffle=False)
        meta = RugdOffroad
    elif args.dataset == "rellis_rugd":
        # Concatenated 7-class off-road training; validate on the RELLIS fold.
        # Expects --data-root pointing to a dir with Rellis-3D/ and RUGD/.
        tr = torch.utils.data.ConcatDataset([
            RellisOffroad(os.path.join(args.data_root, "Rellis-3D"),
                          args.split_train, is_train=True, crop_size=crop,
                          ds_factor=args.ds_factor),
            RugdOffroad(os.path.join(args.data_root, "RUGD"), "train",
                        is_train=True, crop_size=crop),
        ])
        va = RellisOffroad(os.path.join(args.data_root, "Rellis-3D"),
                           args.split_val, is_train=False, crop_size=crop,
                           ds_factor=args.ds_factor,
                           partial=args.partial_val, shuffle=False)
        meta = RellisOffroad
    elif args.dataset == "sunrgbd":
        tr = SunRgbdIndoor(args.data_root, "train", is_train=True, crop_size=crop)
        va = SunRgbdIndoor(args.data_root, "test", is_train=False, crop_size=crop,
                           partial=args.partial_val, shuffle=False)
        meta = SunRgbdIndoor
    else:
        raise ValueError(args.dataset)
    return tr, va, meta.num_classes, meta.class_names, meta.ignore_index


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
class ConfusionMatrix:
    def __init__(self, n: int, ignore: int = 255):
        self.n, self.ignore = n, ignore
        self.mat = np.zeros((n, n), dtype=np.int64)

    def update(self, pred: np.ndarray, gt: np.ndarray):
        k = (gt != self.ignore) & (gt >= 0) & (gt < self.n)
        self.mat += np.bincount(
            self.n * gt[k].astype(int) + pred[k].astype(int),
            minlength=self.n ** 2,
        ).reshape(self.n, self.n)

    def scores(self):
        m = self.mat.astype(np.float64)
        tp = np.diag(m)
        denom = m.sum(1) + m.sum(0) - tp
        iou = np.where(denom > 0, tp / np.maximum(denom, 1e-9), np.nan)
        miou = np.nanmean(iou)
        acc = tp.sum() / max(m.sum(), 1e-9)
        return miou, acc, iou


class ECEMeter:
    """Expected Calibration Error over per-pixel max-probability confidence."""
    def __init__(self, n_bins: int = 15, ignore: int = 255):
        self.bins = np.linspace(0, 1, n_bins + 1)
        self.ignore = ignore
        self.conf_sum = np.zeros(n_bins)
        self.acc_sum = np.zeros(n_bins)
        self.count = np.zeros(n_bins)

    def update(self, conf: np.ndarray, pred: np.ndarray, gt: np.ndarray):
        k = gt != self.ignore
        conf, correct = conf[k], (pred[k] == gt[k]).astype(np.float64)
        idx = np.clip(np.digitize(conf, self.bins) - 1, 0, len(self.count) - 1)
        for b in range(len(self.count)):
            sel = idx == b
            if sel.any():
                self.conf_sum[b] += conf[sel].sum()
                self.acc_sum[b] += correct[sel].sum()
                self.count[b] += sel.sum()

    def ece(self):
        total = self.count.sum()
        if total == 0:
            return float("nan")
        acc = np.where(self.count > 0, self.acc_sum / np.maximum(self.count, 1), 0)
        conf = np.where(self.count > 0, self.conf_sum / np.maximum(self.count, 1), 0)
        return float((self.count / total * np.abs(acc - conf)).sum())


# --------------------------------------------------------------------------- #
# Eval
# --------------------------------------------------------------------------- #
@torch.no_grad()
def evaluate(model, loader, device, num_classes, ignore):
    model.eval()
    cm = ConfusionMatrix(num_classes, ignore)
    ece = ECEMeter(ignore=ignore)
    for rgb, lbl in loader:
        rgb = rgb.to(device, non_blocking=True)
        out = model(rgb, target_size=lbl.shape[-2:])
        mu = out["mu"]
        conf, pred = mu.max(dim=1)
        pred = pred.cpu().numpy()
        gt = lbl.numpy()
        cm.update(pred, gt)
        ece.update(conf.cpu().numpy(), pred, gt)
    miou, acc, iou = cm.scores()
    return miou, acc, iou, ece.ece()


# --------------------------------------------------------------------------- #
# Train
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="SegFormer + EDL outdoor trainer")
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--dataset", default="rellis",
                    choices=["rellis", "rugd", "rellis_rugd", "sunrgbd"],
                    help="rellis/rugd/rellis_rugd = 7-class off-road; "
                         "sunrgbd = 37-class indoor")
    ap.add_argument("--backbone", default="nvidia/mit-b2")
    ap.add_argument("--num-classes", type=int, default=None,
                    help="derived from --dataset when omitted")
    ap.add_argument("--split-train", default="-4")
    ap.add_argument("--split-val", default="4")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=1,
                    help="optimizer step every N batches (effective batch = N*batch-size)")
    ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--crop-size", type=int, nargs=2, default=[540, 960])
    ap.add_argument("--ds-factor", type=float, default=2.0)
    ap.add_argument("--edl-mode", choices=["vanilla", "flexible"], default="vanilla")
    ap.add_argument("--evidence", choices=["softplus", "exp", "relu"], default="softplus")
    ap.add_argument("--edl-form", choices=["log", "digamma", "mse"], default="log")
    ap.add_argument("--kl-max", type=float, default=0.5)
    ap.add_argument("--anneal-frac", type=float, default=0.5,
                    help="KL annealed to kl-max over this fraction of epochs")
    ap.add_argument("--ce-warmup", type=int, default=0)
    ap.add_argument("--lambda-p", type=float, default=1.0, help="flexible F-EDL only")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--val-every", type=int, default=1)
    ap.add_argument("--partial-val", type=int, default=None)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--out-dir", default="checkpoints/segformer_evidential")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out_dir, exist_ok=True)
    crop = tuple(args.crop_size)

    # --- data ---
    train_set, val_set, n_classes, class_names, ignore_index = \
        build_datasets(args, crop)
    if args.num_classes is None:
        args.num_classes = n_classes
    elif args.num_classes != n_classes:
        raise SystemExit(f"--num-classes {args.num_classes} != dataset's {n_classes}")
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_set, batch_size=max(1, args.batch_size // 2),
                            shuffle=False, num_workers=args.workers, pin_memory=True)

    # --- model ---
    flexible = args.edl_mode == "flexible"
    model = build_segformer_evidential(
        backbone=args.backbone, num_classes=args.num_classes,
        flexible=flexible, evidence=args.evidence,
        pretrained=not args.no_pretrained,
    ).to(device)
    if device == "cuda" and torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)
    fwd = (lambda *a, **k: model(*a, **k))

    # --- loss ---
    anneal_epochs = max(1, int(args.epochs * args.anneal_frac))
    criterion = FEDLSegLoss(
        num_classes=args.num_classes, flexible=flexible,
        edl_form=args.edl_form, lambda_kl_max=args.kl_max,
        anneal_epochs=anneal_epochs, ce_warmup_epochs=args.ce_warmup,
        lambda_p=args.lambda_p, ignore_index=ignore_index,
    )

    optim = torch.optim.AdamW(model.parameters(), lr=args.lr,
                              weight_decay=args.weight_decay, betas=(0.9, 0.999))
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp)
    total_iters = args.epochs * len(train_loader)

    print(f"== SegFormer+EDL | {args.dataset} | {args.backbone} | "
          f"classes={args.num_classes} | mode={args.edl_mode} "
          f"| device={device} | iters={total_iters} ==")

    best_miou, it = -1.0, 0
    accum = max(1, args.grad_accum)
    for epoch in range(args.epochs):
        model.train()
        t0, running = time.time(), 0.0
        optim.zero_grad(set_to_none=True)
        for batch_idx, (rgb, lbl) in enumerate(train_loader):
            rgb = rgb.to(device, non_blocking=True)
            lbl = lbl.to(device, non_blocking=True)
            # poly LR
            lr = args.lr * (1 - it / max(1, total_iters)) ** 0.9
            for g in optim.param_groups:
                g["lr"] = lr

            with torch.cuda.amp.autocast(enabled=args.amp):
                out = fwd(rgb, target_size=lbl.shape[-2:])
                loss = criterion(out, lbl, epoch=epoch)["loss"] / accum
            scaler.scale(loss).backward()
            if (batch_idx + 1) % accum == 0:
                scaler.step(optim)
                scaler.update()
                optim.zero_grad(set_to_none=True)

            running += loss.item() * accum
            it += 1
            if it % 50 == 0:
                print(f"  e{epoch} it{it}/{total_iters} lr{lr:.2e} "
                      f"loss {running / 50:.4f}")
                running = 0.0

        dt = time.time() - t0
        print(f"[epoch {epoch}] done in {dt:.0f}s")

        if (epoch + 1) % args.val_every == 0 or epoch == args.epochs - 1:
            miou, acc, iou, ece = evaluate(
                model, val_loader, device, args.num_classes, ignore_index)
            per_cls = ", ".join(f"{n}:{v:.3f}" for n, v in
                                zip(class_names, iou))
            print(f"[eval e{epoch}] mIoU {miou:.4f} | Acc {acc:.4f} | "
                  f"ECE {ece:.4f}\n            IoU[{per_cls}]")
            state = (model.module if hasattr(model, "module") else model).state_dict()
            ckpt = {
                "state_dict": state, "epoch": epoch,
                "num_classes": args.num_classes,
                "class_names": class_names,
                "dataset": args.dataset,
                "backbone": args.backbone, "edl_mode": args.edl_mode,
                "evidence": args.evidence, "miou": miou, "ece": ece,
                "normalization": "imagenet_rgb",
            }
            torch.save(ckpt, os.path.join(args.out_dir, "last.pth"))
            if miou > best_miou:
                best_miou = miou
                torch.save(ckpt, os.path.join(args.out_dir, "best.pth"))
                print(f"            * new best mIoU {miou:.4f} -> best.pth")

    print(f"== done. best mIoU {best_miou:.4f} | ckpts in {args.out_dir} ==")


if __name__ == "__main__":
    main()
