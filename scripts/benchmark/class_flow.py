#!/usr/bin/env python3
"""Where does a class disappear between the frames and the map?"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from benchmark.frame_format import read_frame
NAMES = ["water","object","paved","unpaved","dirt","grass","vegetation"]
d = sys.argv[1]; stride = int(sys.argv[2]) if len(sys.argv) > 2 else 5
idx = json.load(open(os.path.join(d, "index.json")))
C = idx["num_classes"]
gt_all = np.zeros(C, np.int64); pred_all = np.zeros(C, np.int64)
gt_ins = np.zeros(C, np.int64); pred_ins = np.zeros(C, np.int64)
conf_by_class = [[] for _ in range(C)]
vac_by_class = [[] for _ in range(C)]
for i, fr in enumerate(idx["frames"]):
    f = read_frame(os.path.join(d, fr["file"]))
    a, gt = f["alpha"], f["gt"]
    S = a.sum(1); pred = a.argmax(1)
    conf = a.max(1) / S; vac = C / S
    m = gt != 255
    np.add.at(gt_all, gt[m].astype(int), 1)
    np.add.at(pred_all, pred, 1)
    if i % stride == 0:
        np.add.at(gt_ins, gt[m].astype(int), 1)
        np.add.at(pred_ins, pred, 1)
        for c in range(C):
            sel = pred == c
            if sel.any():
                conf_by_class[c].append(float(conf[sel].mean()))
                vac_by_class[c].append(float(vac[sel].mean()))
print(f"{d.split('/')[-1]}  {len(idx['frames'])} frames, stride {stride}\n")
print(f"{'class':<11} {'GT all':>11} {'pred all':>11} {'GT ins':>10} {'pred ins':>10} {'mean conf':>10} {'mean vac':>10}")
for c in range(C):
    mc = np.mean(conf_by_class[c]) if conf_by_class[c] else float('nan')
    mv = np.mean(vac_by_class[c]) if vac_by_class[c] else float('nan')
    print(f"{NAMES[c]:<11} {gt_all[c]:>11} {pred_all[c]:>11} {gt_ins[c]:>10} {pred_ins[c]:>10} {mc:>10.3f} {mv:>10.4f}")
tot = pred_ins.sum()
print(f"\ninserted-frame predicted share: " + ", ".join(
    f"{NAMES[c]} {100.0*pred_ins[c]/tot:.3f}%" for c in range(C)))
