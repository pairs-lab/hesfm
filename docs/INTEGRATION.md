> **Historical note (2026-06):** this document described the original F-EDL
> delivery plan. The integration it describes is complete; the evidential
> pipeline now lives in the package itself (see `docs/STRUCTURE.md`).

# HESFM — Evidential Perception Add-on

This bundle adds **Flexible Evidential Deep Learning (F-EDL)** to your HESFM
pipeline so that the segmentation front-end produces honest per-pixel
uncertainty (Dirichlet vacuity) consumed by an **uncertainty-aware BKI**
update on the C++ mapper side.

After integrating these files, the full HESFM pipeline becomes evidential
end-to-end and the **"Evidential" in your paper title is fully justified**:

| Stage | Evidential component |
|---|---|
| Perception (ESANet + F-EDL) | Per-pixel Dirichlet $\hat{\alpha}_i$, vacuity $u_i$ |
| Cloud building | Uncertainty-gated point selection (Eq. 15 in Kim et al.) |
| BKI update | Continuous Categorical likelihood with $p_i$ (Eq. 14) |
| Adaptive kernel | Length-scale modulated by $u_i$ |

---

## File Layout

Drop these files into your existing repo at the indicated paths. **Nothing
gets deleted** — the new node names are distinct from the old ones.

```
hesfm/
├── scripts/
│   ├── evidential/                              ← NEW Python package
│   │   ├── __init__.py
│   │   ├── evidential_head.py                   ← drop-in EvidentialHead
│   │   ├── esanet_evidential.py                 ← ESANet wrapper
│   │   ├── fedl_loss.py                         ← F-EDL training losses
│   │   └── tests/
│   │       └── test_evidential.py               ← 11 unit tests (all green)
│   │
│   ├── training/                                ← NEW
│   │   └── train_esanet_evidential.py
│   │
│   ├── esanet_evidential_node.py                ← NEW ROS node
│   └── uncertainty_aware_semantic_cloud_node.py ← NEW ROS node
│
├── include/hesfm/
│   └── uncertainty_aware_bki.h                  ← NEW C++ header
│
├── config/
│   ├── evidential_params.yaml                   ← NEW
│   └── uncertainty_aware_bki.yaml               ← NEW
│
├── launch/
│   └── hesfm_evidential.launch                  ← NEW launch
│
└── test/
    └── test_uabki.cpp                           ← NEW C++ test
```

---

## Quick Integration

### 1. Copy files into your repo

```bash
# Assume you've cloned both repos side by side
cd ~/hesfm_ws/src/hesfm
cp -r /path/to/hesfm_additions/scripts/evidential                 scripts/
cp -r /path/to/hesfm_additions/scripts/training                   scripts/
cp /path/to/hesfm_additions/scripts/esanet_evidential_node.py     scripts/
cp /path/to/hesfm_additions/scripts/uncertainty_aware_semantic_cloud_node.py scripts/
cp /path/to/hesfm_additions/include/hesfm/uncertainty_aware_bki.h include/hesfm/
cp /path/to/hesfm_additions/config/*.yaml                         config/
cp /path/to/hesfm_additions/launch/hesfm_evidential.launch        launch/
cp /path/to/hesfm_additions/test/test_uabki.cpp                   test/
chmod +x scripts/esanet_evidential_node.py
chmod +x scripts/uncertainty_aware_semantic_cloud_node.py
```

### 2. Rebuild

```bash
cd ~/hesfm_ws
catkin build hesfm
source devel/setup.bash
```

### 3. Train an evidential ESANet (one-time, on RTX dev machine)

```bash
cd ~/hesfm_ws/src/hesfm
python scripts/training/train_esanet_evidential.py \
    --pretrained ./checkpoints/r34_NBt1D.pth \
    --data-root  /datasets/nyuv2 \
    --epochs 80 --batch-size 8 --lr 1e-4 \
    --ce-warmup 5 --anneal-epochs 30 \
    --lambda-kl-max 0.5 --lambda-f 0.05 \
    --out ./checkpoints/esanet_r34_evidential.pth
```

The training schedule follows Kim et al. IROS 2024:

* **Epochs 0-4** — pure cross-entropy warmup (preserves pretrained features).
* **Epochs 5+** — F-EDL composite loss.
* **λ_kl** — annealed linearly from 0 to 0.5 over 30 epochs.
* **λ_f** — fixed 0.05 (F-EDL functional regulariser, safe for segmentation).

### 4. (Jetson only) Export to ONNX → TensorRT

```python
import torch
from evidential import EvidentialESANet
from src.models.model import ESANet

bb = ESANet(num_classes=40, encoder='resnet34',
            encoder_block='NonBottleneck1D', modality='rgbd')
model = EvidentialESANet(bb, num_classes=40, flexible=True)
state = torch.load('checkpoints/esanet_r34_evidential.pth', map_location='cpu')
model.load_state_dict(state['state_dict'])
model.eval()
model.export_onnx('checkpoints/esanet_r34_evidential.onnx',
                  height=480, width=640, opset=11)
```

Then on the Jetson:

```bash
/usr/src/tensorrt/bin/trtexec \
    --onnx=checkpoints/esanet_r34_evidential.onnx \
    --saveEngine=checkpoints/esanet_r34_evidential_fp16.engine \
    --fp16 --memPoolSize=workspace:1024MiB
```

The exported graph emits two outputs: `prob` `[B, C, H, W]` and `uncertainty`
`[B, H, W]`. The internal `α` and `evidence` tensors are intentionally
dropped to keep the engine compact.

### 5. Launch

```bash
# RTX dev machine
roslaunch hesfm hesfm_evidential.launch backend:=torch

# Jetson Orin AGX
roslaunch hesfm hesfm_evidential.launch backend:=trt use_rviz:=false
```

---

## C++ Mapper Integration

The C++ header `uncertainty_aware_bki.h` provides a drop-in replacement
for the BKI update step inside `hesfm_mapper_node.cpp`. Existing usage:

```cpp
// OLD: standard S-BKI update with one-hot label
voxel.alpha[label] += k_value;
```

becomes:

```cpp
#include "hesfm/uncertainty_aware_bki.h"

hesfm::UABKIParams ua_params;
nh_.param("uncertainty_aware_bki/l_base", ua_params.l_base, 0.30);
nh_.param("uncertainty_aware_bki/beta",   ua_params.beta,   0.5);
nh_.param("uncertainty_aware_bki/gamma",  ua_params.gamma,  3.0);
nh_.param("uncertainty_aware_bki/u_thr",  ua_params.u_thr,  0.7);
nh_.param("uncertainty_aware_bki/use_adaptive_thr",
          ua_params.use_adaptive_thr, true);

// In the cloud callback, build observations from the new PointCloud2 fields:
std::vector<hesfm::EvidentialObservation> obs;
for (const auto& point : cloud_iter) {
  hesfm::EvidentialObservation o;
  o.position      = Eigen::Vector3d(point.x, point.y, point.z);
  o.probabilities = point.probs;        // C-vector, parsed from /hesfm/semantic_cloud
  o.uncertainty   = point.uncertainty;
  obs.push_back(o);
}

// Then per voxel touched by these observations:
hesfm::update_voxel_ua_bki(voxel, voxel_center, obs, ua_params, num_classes_);
```

---

## What Changes In Your Paper

You can now cleanly defend the title by referring to two layers of evidence:

> *"We term our system evidential at two complementary levels.
> (i) Per-pixel level: a Flexible Evidential Deep Learning head replaces
> ESANet's softmax classifier, producing a per-pixel Dirichlet
> distribution from which the semantic probability $p_i$ and the
> predictive vacuity $u_i = C/S_i$ are read out in a single forward pass.
> (ii) Voxel level: each map cell maintains a Dirichlet posterior
> $\text{Dir}(\boldsymbol{\alpha}_t)$ that is updated through the
> Continuous Categorical likelihood (Eq. 14) with a kernel whose length
> scale is modulated by $u_i$ (Eq. 15)."*

For methodology detail, cite **Kim et al. IROS 2024** (Section III.B–III.C) and
**Yoon & Kim NeurIPS 2025** (F-EDL). Both are referenced in the file headers.

---

## Verification

All math has been unit-tested:

```bash
# Python: 11 tests, all pass (including a regression test that catches the
# common KL-Dirichlet sign-error pitfall)
cd scripts && python -m pytest evidential/tests/ -v

# C++: math sanity for the sparse kernel, adaptive kernel, and voxel update
cd test && g++ -std=c++17 -I ../include -I /usr/include/eigen3 \
    test_uabki.cpp -o test_uabki && ./test_uabki
```

Verified outputs (from this delivery):

```
============================== 11 passed in 6.82s ==============================
sparse_kernel(0, 1, 1) = 1  (expect 1.0)
ua_kernel(d=0.1, u=0.9) = 0  (expect 0)
ua_kernel(0.1, u=0.05) = 0.953025  vs (0.1, u=0.30) = 0.805177
After updates argmax = 0  (expect 0)
After updates vacuity = 0.8
Multi-obs voxel argmax: 0, vacuity: 0.554972, confidence: 0.879367
All C++ tests passed.
```

---

## References

* Kim, Seo, Min, *Evidential Semantic Mapping in Off-road Environments with
  Uncertainty-aware Bayesian Kernel Inference*, IROS 2024.
* Yoon, Kim, *Uncertainty Estimation by Flexible Evidential Deep Learning*,
  NeurIPS 2025. ([code](https://github.com/TaeseongYoon/F-EDL))
* Sensoy, Kaplan, Kandemir, *Evidential Deep Learning to Quantify
  Classification Uncertainty*, NeurIPS 2018.
* Junwon-Vision, *EvSemMap*, IROS 2024 reference implementation.
  ([code](https://github.com/junwon-vision/EvSemMap))
* Gan et al., *Bayesian Spatial Kernel Smoothing for Scalable Dense
  Semantic Mapping (S-BKI)*, IEEE RA-L 2020.
