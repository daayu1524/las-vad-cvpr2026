# LAS-VAD (CVPR 2026) — Independent PyTorch Reproduction & Mechanism Diagnostics

[![Paper DOI](https://img.shields.io/badge/CVPR%202026-10.1109%2FCVPR54509.2026.02663-blue)](https://doi.org/10.1109/CVPR54509.2026.02663)
[![arXiv](https://img.shields.io/badge/arXiv-2603.00550-b31b1b.svg)](https://arxiv.org/abs/2603.00550)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An independent, modular, end-to-end PyTorch reproduction of the CVPR 2026 paper:

> **Weakly Supervised Video Anomaly Detection with Anomaly-Connected Components and Intention Reasoning (LAS-VAD)**  
> Yu Wang and Shengjie Zhao, *IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 2026.  
> DOI: `10.1109/CVPR54509.2026.02663` · arXiv: [`2603.00550`](https://arxiv.org/abs/2603.00550)

---

## Overview / 项目简介

This repository provides a clean, from-scratch PyTorch implementation of **LAS-VAD**, complete with:
- All four core architectural modules from §3.1–§3.4 (Local-Window Transformer + Global Similarity/Distance GCN, LLM Anomaly Attribute Guidance **AAT**, Intention Awareness Mechanism **IAM**, and Anomaly-Connected Components **ACC** with both DFS and K-Means($k=r$) modes).
- **Six documented engineering and mathematical fixes** addressing under-specified or numerically fragile details in the paper equations.
- Full benchmark reproductions across **XD-Violence** (CLIP & I3D) and **UCF-Crime** (CLIP & I3D), all **Table 5 / Fig. 2 / Table 6** ablations on XD-Violence (CLIP), and **Post-Hoc Forensics** (feature-bank norm audit, RankAudit Pooled `A` vs. Within-Video Macro `M` decomposition, and AutoLoc OIC-NMS protocol sensitivity).
- Deterministic CPU unit & smoke tests (**8/8 `pytest` passing**) and reproducible plotting scripts.

本项目提供了 CVPR 2026 论文 **LAS-VAD** 的独立模块化 PyTorch 复现，覆盖 Local Transformer + Global GCN 骨干、LLM 异常属性引导（AAT）、意图感知机制（IAM）与异常连通分量伪标签生成（ACC，支持 DFS 与 K-Means 对照），并系统记录了 6 处核心数学/工程修复、12 组完整主实验与消融实验结果，以及针对论文声称指标差异的 Post-Hoc 机制诊断分析。

---

## Architecture & Six Engineering Fixes

| Module | Paper Reference | Implementation Highlights & Engineering Fixes |
|---|---|---|
| [`las_vad/data/datasets.py`](las_vad/data/datasets.py) | §4.1 Datasets & MIL | Supports CLIP (`512-d`) and I3D (`1024/2048-d`); explicit `valid_mask` ($L=256$) during training, balanced 32 Normal + 32 Abnormal sampling, native-length chunked multi-crop inference, and multi-label XD-Violence parsing. |
| [`las_vad/models/temporal_backbone.py`](las_vad/models/temporal_backbone.py) | §3.1 Local Trans. + Eq. (1) GCN | **Fix #1 & #2**: `Identity` for CLIP, `Linear(D_in, 512) + LayerNorm` for I3D; Pre-LN + LayerScale local-window attention + threshold-sparse similarity/distance dual-branch residual GCN with strict zero-isolation on padded tails (`max_diff < 1e-6`). |
| [`las_vad/models/cross_modal_attr.py`](las_vad/models/cross_modal_attr.py) + [`anomaly_attributes.json`](las_vad/configs/anomaly_attributes.json) | §3.1 Fig. 1 AAT | **Fix #3**: Bundled offline GPT-4-style and DeepSeek-V3-style anomaly attribute descriptions (UCF 14 classes + XD 7 classes); frozen OpenAI CLIP ViT-B/16 text encoder; residual gated fusion $[X_{\text{lang}}, X_{\text{aux}}] \to X_{\text{text}}$ preserving zero-shot geometry at step 0. |
| [`las_vad/models/iam_module.py`](las_vad/models/iam_module.py) | §3.2 Eq. (10)–(11) IAM | **Fix #4**: Boundary-masked kinematic differences ($X_p, X_v, X_a$) preventing padding spikes; momentum prototype bank $Z$ ($\beta=0.1$) updated via EMA only in `train()` and strictly frozen in `eval()`; bounded positive modulation $\tilde{w}_{\text{int}} = (1+\cos)/2 \in [0,1]$; InfoNCE denominator includes positive sample guaranteeing $\mathcal{L}_{\text{cst}} \ge 0$. |
| [`las_vad/models/acc_module.py`](las_vad/models/acc_module.py) | §3.3 Eq. (12)–(13) ACC & Fig. 2 | **Fix #5**: Cross-modal rectified affinity $\hat{\mathcal{A}}_w$ ($\eta=0.5, \tau=0.9$) + iterative DFS connected components and K-Means($k=r$) ablation mode; training-time video-level GT label prior masking (normal videos locked to class `0`, abnormal restricted to $\{0\} \cup \mathcal{G}_i$) and `detach()` on pseudo-labels. |
| [`las_vad/engine/losses.py`](las_vad/engine/losses.py) & [`metrics.py`](las_vad/engine/metrics.py) | §3.1 Eq. (2)–(9) & §3.4 Eval | **Fix #6**: Complete dual-branch BCE $\mathcal{L}_{\text{ags}}$ (suppressing normal Top-$K$ false positives), multi-label normalized $\mathcal{L}_{\text{fg}}$ + logit-space MIL, $\mathcal{L}_{\text{aux}}$, $\lambda=0.3$ consistency $\mathcal{L}_{\text{reg}}$, and exact AutoLoc OIC + class-wise temporal NMS + VOC-style `mAP@IoU (0.1..0.5, AVG)`. |

---

## Reproduced Results Summary

All 12 Stage-3 experiments and 4 Post-Hoc diagnostic sweeps are stored in [`las_vad/results/`](las_vad/results/) ([`stage3_summary_table.csv`](las_vad/results/stage3_summary_table.csv), [`posthoc_diagnostics.json`](las_vad/results/posthoc_diagnostics.json)).

### 1. Main Coarse-Grained & Fine-Grained Benchmarks (Tables 1–4)

| Benchmark | Backbone | Metric | VadCLIP (AAAI 24) | 3rd-Party Repro | Paper Claim (CVPR 26) | **Repro Full LAS-VAD (Default $\theta_s=0.2$)** | **Repro Best Ablation / Post-Hoc Multi-Th OIC-NMS** |
|---|---|---|---|---:|---:|---:|---:|
| **XD-Violence** | CLIP | Coarse AP (%) | 84.51 | — | 87.92 | **81.14** *(AUC 93.96)* | **82.25** (`+IAM`, AUC 94.14) / **81.93** (`q_b1`) |
| **XD-Violence** | CLIP | Fine mAP AVG (%) | 24.70 | — | 36.89 | **19.77** *(ep6: 21.43)* | **24.14** (`+AAT`, ep10: 25.33) / **22.13** ($q^l$ multi-th) |
| **XD-Violence** | I3D | Coarse AP (%) | — | — | 89.96 | **76.65** *(AUC 92.52)* | **77.36** (`q_b1`) |
| **XD-Violence** | I3D | Fine mAP AVG (%) | — | — | — | **22.77** *(ep2: 23.91)* | **24.72** ($p^f$ multi-th OIC-NMS) |
| **UCF-Crime** | CLIP | Coarse ROC-AUC (%) | 88.02 | 84.80 | 90.86 | **85.89** *(AP 27.76)* | **85.89** (`Fused`) / **28.16 AP** (`IAM q_a`) |
| **UCF-Crime** | CLIP | Fine mAP AVG (%) | 6.68 | 5.02 | 15.62 | **7.80** *(ep9: 7.84)* | **9.65** ($p^f$ multi-th OIC-NMS, `w=9`; ReFLIP: 9.62) |
| **UCF-Crime** | I3D | Coarse ROC-AUC (%) | — | — | 91.05 | **81.04** *(ep4: 81.19)* | **81.53** (`AAT q_l`) / **81.45** (`IAM q_a`) |
| **UCF-Crime** | I3D | Fine mAP AVG (%) | — | — | — | **6.31** | **6.69** ($\theta_s=0.15$) |

### 2. Component Ablations, Clustering & LLM Sensitivity on XD-Violence (CLIP)

| Run | AAT | ACC | IAM | Variant | Coarse AP (%) | Coarse AUC (%) | mAP@0.1 | mAP@0.2 | mAP@0.3 | mAP@0.4 | mAP@0.5 | **mAP AVG** |
|---|:---:|:---:|:---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `xd_clip_ab_base` | ✗ | ✗ | ✗ | Baseline | 81.87 | 93.90 | 36.51 | 29.39 | 22.98 | 18.11 | 13.52 | **24.10** *(ep9: 25.48)* |
| `xd_clip_ab_aat` | ✓ | ✗ | ✗ | +AAT | 81.97 | 93.94 | **36.84** | **29.53** | 22.73 | **18.11** | 13.46 | **24.14** *(ep10: 25.33)* |
| `xd_clip_ab_acc` | ✗ | ✓ | ✗ | +ACC (DFS) | 81.37 | 93.84 | 34.09 | 28.43 | 22.73 | 18.03 | **13.70** | **23.40** |
| `xd_clip_ab_iam` | ✗ | ✗ | ✓ | +IAM | **82.25** | **94.14** | 33.27 | 26.75 | 20.45 | 15.78 | 12.01 | **21.65** *(ep10: 24.40)* |
| `xd_clip_ab_aat_acc` | ✓ | ✓ | ✗ | +AAT+ACC | 80.79 | 93.77 | 34.07 | 27.85 | 22.02 | 17.58 | 13.47 | **23.00** |
| `xd_clip_ab_acc_iam` | ✗ | ✓ | ✓ | +ACC+IAM | 81.00 | 93.85 | 31.59 | 24.30 | 18.12 | 14.02 | 11.29 | **19.86** *(ep6: 21.61)* |
| `xd_clip_full` | ✓ | ✓ | ✓ | Full (DFS + GPT-4) | 81.14 | 93.96 | 31.71 | 24.29 | 17.99 | 13.78 | 11.06 | **19.77** *(ep6: 21.43)* |
| `xd_clip_ab_kmeans` | ✓ | ✓ | ✓ | Fig. 2 K-Means($k=r$) | 81.12 | 93.95 | 31.75 | 24.42 | 18.04 | 13.96 | 10.91 | **19.82** |
| `xd_clip_ab_deepseek` | ✓ | ✓ | ✓ | Table 6 DeepSeek-V3 | 81.15 | 93.96 | 31.49 | 24.20 | 17.70 | 13.70 | 10.84 | **19.59** |

### 3. Post-Hoc Diagnostics (RankAudit & OIC-NMS Sensitivity)

| Checkpoint | Pooled AUC `A` (%) | Abn-Only AUC (%) | Within-Video Macro AUC `M` (Fused / IAM $1-q^a_0$) | Single $\theta_s=0.2$ (`w=1` / `w=5`) | Best Post-Hoc OIC-NMS mAP AVG (%) |
|---|---:|---:|---:|---:|---:|
| **XD-CLIP Full** | 93.96 | 80.84 | 75.77 / 75.52 | 18.19 / 19.77 | **21.51** ($p^f$) / **22.13** ($q^l$) |
| **XD-I3D Full** | 92.52 | 78.16 | 76.29 / **76.30** | 18.90 / 22.77 | **24.72** ($p^f$) |
| **UCF-CLIP Full** | 85.89 | 66.15 | 70.39 / **71.46** | 5.21 / 7.80 | **9.65** ($p^f$, `w=9`) |
| **UCF-I3D Full** | 81.04 | 60.92 | **67.63** / 67.32 | 4.09 / 6.31 | **6.69** ($p^f$, $\theta_s=0.15$) |

### Visual Previews

| Coarse ROC & PR Curves | Ablation Comparison (Table 5 / Fig. 2 / Table 6) |
|---|---|
| ![ROC and PR Curves](las_vad/results/plots/roc_pr_curves.png) | ![Ablation Comparison](las_vad/results/plots/ablation_comparison.png) |

| Qualitative Fine-Grained Curves (`w/o IAM` vs `w/ IAM`) | RankAudit (`A` vs `M`) & OIC-NMS Sensitivity |
|---|---|
| ![Qualitative IAM Curves](las_vad/results/plots/qualitative_iam.png) | ![Diagnostics RankAudit OIC](las_vad/results/plots/diagnostics_rankaudit_oic.png) |

---

## Quick Start

### 1. Environment Setup

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

> **Note for CLIP text encoding**: To extract frozen OpenAI CLIP ViT-B/16 text embeddings (`X_lang`, `X_aux`) from scratch, place OpenAI `ViT-B-16.pt` at `<path/to/weights/ViT-B-16.pt>` and clone [VadCLIP](https://github.com/nwpu-zxr/VadCLIP) (or provide a compatible `clip` package) at `<path/to/third_party/VadCLIP/src>`.

### 2. Run Unit & CPU Smoke Tests (No Dataset Required)

```bash
PYTHONPATH=. python -m pytest -v
```

Expected output: **8 passed** (finite gradients across `512/1024/2048-d`, padding isolation `< 1e-6`, IAM prototype EMA & non-negative InfoNCE, ACC DFS/K-Means & label-prior masking, AutoLoc OIC-NMS exactness, and end-to-end CPU train/eval smoke test).

### 3. Regenerate Figures from Included Results

```bash
PYTHONPATH=. python -m las_vad.scripts.plot_results --results-dir las_vad/results
```

### 4. GPU Training, Full Suite & Post-Hoc Diagnostics

Prepare pre-extracted features and official split annotations following the standard UCF-Crime / XD-Violence layout, then run:

```bash
# Single experiment (e.g., UCF-Crime CLIP full LAS-VAD)
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python -u -m las_vad.scripts.run_experiment \
  --dataset ucf --backbone clip --run-name ucf_clip_full --out-dir las_vad/results/main \
  --ucf-clip-root <path/to/ucf_clip_features> \
  --ucf-bank-root <path/to/ucf_i3d_bank> \
  --ucf-splits-dir <path/to/ucf_crime/official_splits> \
  --clip-ckpt <path/to/weights/ViT-B-16.pt> \
  --vadclip-src <path/to/third_party/VadCLIP/src> \
  --lr 5e-5 --epochs 10 --mem-frac 0.50

# Full Stage 3 suite (4 main benchmarks + 8 XD-CLIP ablations)
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python -u -m las_vad.scripts.run_suite \
  --stage stage3 --mem-frac 0.50 --lr-xd-clip 1e-4 --lr-clip 5e-5 --lr-i3d 1e-4 \
  --xd-clip-root <path/to/xd_clip_features> \
  --xd-i3d-root <path/to/xd_i3d_features> \
  --xd-splits-dir <path/to/xd_violence/official_splits> \
  --ucf-clip-root <path/to/ucf_clip_features> \
  --ucf-bank-root <path/to/ucf_i3d_bank> \
  --ucf-splits-dir <path/to/ucf_crime/official_splits> \
  --clip-ckpt <path/to/weights/ViT-B-16.pt> \
  --vadclip-src <path/to/third_party/VadCLIP/src>

# Post-hoc checkpoint diagnostics (feature-bank audit, RankAudit A/M, OIC-NMS sweep)
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python -u -m las_vad.scripts.diagnose_checkpoints \
  --results-dir las_vad/results --mem-frac 0.50 \
  --xd-clip-root <path/to/xd_clip_features> \
  --xd-i3d-root <path/to/xd_i3d_features> \
  --xd-splits-dir <path/to/xd_violence/official_splits> \
  --ucf-clip-root <path/to/ucf_clip_features> \
  --ucf-bank-root <path/to/ucf_i3d_bank> \
  --ucf-splits-dir <path/to/ucf_crime/official_splits> \
  --clip-ckpt <path/to/weights/ViT-B-16.pt> \
  --vadclip-src <path/to/third_party/VadCLIP/src>
```

---

## Repository Structure

```text
.
├── las_vad/
│   ├── configs/
│   │   ├── anomaly_attributes.json   # Offline GPT-4 & DeepSeek-V3 attribute prompts (UCF & XD)
│   │   └── presets.py                # LASVADConfig & dataset class schemas
│   ├── data/
│   │   ├── datasets.py               # CLIP/I3D loaders, valid-length masking, GT parsers
│   │   └── text_cache.py             # Frozen CLIP ViT-B/16 text embedding extractor/cache
│   ├── models/
│   │   ├── temporal_backbone.py      # Local-window Transformer + Global Similarity/Distance GCN
│   │   ├── cross_modal_attr.py       # AAT cross-modal alignment & gated attribute fusion
│   │   ├── iam_module.py             # Kinematic IAM + momentum prototypes + InfoNCE loss
│   │   ├── acc_module.py             # Cross-modal rectified ACC (DFS & K-Means)
│   │   └── las_vad.py                # End-to-end LAS-VAD assembly
│   ├── engine/
│   │   ├── losses.py                 # Dual-branch MIL, fine-grained, auxiliary & reg losses
│   │   ├── metrics.py                # Coarse AP/AUC & AutoLoc OIC-NMS fine-grained mAP@IoU
│   │   └── trainer.py                # GPU-safe training & native-length evaluation loop
│   ├── scripts/
│   │   ├── run_experiment.py         # Single-run CLI
│   │   ├── run_suite.py              # Stage 2 & Stage 3 full benchmark/ablation runner
│   │   ├── diagnose_checkpoints.py   # Post-hoc RankAudit & OIC-NMS diagnostic suite
│   │   └── plot_results.py           # Publication figure generator
│   └── results/                      # Summary CSV/JSON tables, diagnostics & plots (no *.pt)
├── tests/
│   └── test_las_vad.py               # 8 deterministic unit & end-to-end CPU smoke tests
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Citation

If you find the original LAS-VAD method or this reproduction useful, please cite the original CVPR 2026 paper:

```bibtex
@inproceedings{wang2026lasvad,
  title     = {Weakly Supervised Video Anomaly Detection with Anomaly-Connected Components and Intention Reasoning},
  author    = {Wang, Yu and Zhao, Shengjie},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2026},
  doi       = {10.1109/CVPR54509.2026.02663}
}
```

## Disclaimer & License

This codebase is an independent reproduction released under the [MIT License](LICENSE). All credit for the LAS-VAD method belongs to the original authors (Yu Wang & Shengjie Zhao, CVPR 2026). Users must obtain the UCF-Crime and XD-Violence datasets and pre-trained CLIP weights separately in accordance with their respective upstream terms.
