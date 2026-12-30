"""Fast GPU-0 post-hoc diagnostic on saved LAS-VAD checkpoints (pure inference, no retraining).

Evaluates:
  1. Feature bank forensics (crop count, dimensionality, L2 norm distribution).
  2. Coarse-grained branch decomposition & RankAudit metrics:
     - Pooled Frame AP & ROC-AUC (A) for fused, q_b1, 1-p_f[0], 1-q_m[0], 1-q_l[0], 1-q_a[0].
     - Abnormal-only Pooled AUC (AUC_abn) & Within-Video Macro AUC (M).
  3. Fine-grained OIC-NMS post-hoc sensitivity:
     - Paper literal single theta_s=0.2 vs VadCLIP/AutoLoc multi-threshold sweep.
     - Per-branch fine mAP (p_f, q_m, q_l, q_a) and probability calibration stats.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score
import torch

from las_vad.configs.presets import LASVADConfig
from las_vad.data.datasets import (
    DatasetBundle,
    GTInterval,
    TestVideoItem,
    load_ucf_dataset,
    load_xd_dataset,
    split_feat_for_inference,
)
from las_vad.data.text_cache import extract_or_load_clip_text_embeddings
from las_vad.engine.metrics import (
    Proposal,
    compute_coarse_metrics,
    compute_detection_map,
    expand_snippet_scores,
    generate_fine_proposals,
)
from las_vad.engine.trainer import configure_gpu_0
from las_vad.models.las_vad import LASVAD


def feature_bank_stats(bundle: DatasetBundle) -> dict[str, Any]:
    """Inspect training/test feature shapes, crop counts, and L2 norms."""
    tr_norms = np.linalg.norm(bundle.abn_x[: min(200, len(bundle.abn_x))].astype(np.float32), axis=-1)
    tr_valid_norms = tr_norms[tr_norms > 1e-6]
    te_crops = sorted({int(it.features.shape[0]) for it in bundle.test_items})
    te_norms = []
    for it in bundle.test_items[: min(100, len(bundle.test_items))]:
        nrm = np.linalg.norm(it.features.astype(np.float32), axis=-1)
        te_norms.append(float(nrm.mean()))
    return {
        "dataset": bundle.name,
        "backbone": bundle.backbone,
        "d_in": int(bundle.d_in),
        "train_normal_views": int(len(bundle.nor_x)),
        "train_abnormal_views": int(len(bundle.abn_x)),
        "test_videos": int(len(bundle.test_items)),
        "test_crop_counts": te_crops,
        "train_valid_l2_norm_mean": round(float(tr_valid_norms.mean()), 4) if len(tr_valid_norms) else 0.0,
        "train_valid_l2_norm_std": round(float(tr_valid_norms.std()), 4) if len(tr_valid_norms) else 0.0,
        "test_l2_norm_mean": round(float(np.mean(te_norms)), 4) if te_norms else 0.0,
    }


@torch.inference_mode()
def collect_video_predictions(
    model: LASVAD,
    test_items: list[TestVideoItem],
    max_len: int,
    device: torch.device,
    infer_batch_size: int = 64,
) -> list[dict[str, Any]]:
    """Run batched native-length multi-crop inference returning all per-branch snippet timelines."""
    model.eval()
    chunk_buf: list[np.ndarray] = []
    len_buf: list[np.ndarray] = []
    video_spans: list[tuple[int, int, int, int]] = []
    cursor = 0
    for item in test_items:
        raw_crops = item.features
        nc, t_orig, _ = raw_crops.shape
        n_sp = 0
        for c in range(nc):
            sp, sp_lens, _ = split_feat_for_inference(raw_crops[c].astype(np.float32), max_len=max_len)
            chunk_buf.append(sp)
            len_buf.append(sp_lens)
            n_sp = sp.shape[0]
        video_spans.append((cursor, nc, n_sp, t_orig))
        cursor += nc * n_sp

    all_x = np.concatenate(chunk_buf, axis=0)
    all_l = np.concatenate(len_buf, axis=0)
    keys = ("coarse_fused", "q_b1", "p_f", "q_m", "q_l", "q_a")
    parts: dict[str, list[torch.Tensor]] = {k: [] for k in keys}
    has_qa = False

    for st in range(0, len(all_x), infer_batch_size):
        bx = torch.from_numpy(all_x[st : st + infer_batch_size]).to(device, non_blocking=True)
        bl = torch.from_numpy(all_l[st : st + infer_batch_size]).to(device, non_blocking=True)
        out = model(bx, lengths=bl)
        for k in keys:
            val = out.get(k)
            if isinstance(val, torch.Tensor):
                parts[k].append(val.cpu())
                if k == "q_a":
                    has_qa = True

    cats = {k: torch.cat(v, dim=0) for k, v in parts.items() if v}
    num_classes = cats["p_f"].shape[-1]

    preds: list[dict[str, Any]] = []
    for item, (c_start, nc, n_sp, t_orig) in zip(test_items, video_spans):
        c_end = c_start + nc * n_sp
        entry: dict[str, Any] = {"item": item}
        for k in ("coarse_fused", "q_b1"):
            entry[k] = cats[k][c_start:c_end].view(nc, n_sp * max_len)[:, :t_orig].mean(dim=0).numpy().astype(np.float32)
        for k in ("p_f", "q_m", "q_l"):
            entry[k] = (
                cats[k][c_start:c_end]
                .view(nc, n_sp * max_len, num_classes)[:, :t_orig, :]
                .mean(dim=0)
                .numpy()
                .astype(np.float32)
            )
        if has_qa:
            entry["q_a"] = (
                cats["q_a"][c_start:c_end]
                .view(nc, n_sp * max_len, num_classes)[:, :t_orig, :]
                .mean(dim=0)
                .numpy()
                .astype(np.float32)
            )
        preds.append(entry)
    return preds


def compute_rankaudit_coarse(
    preds: list[dict[str, Any]],
    score_fn,
    snippet_len: int = 16,
) -> dict[str, float]:
    """Compute Pooled AUC (A), Pooled AP, Abnormal-only Pooled AUC, and Within-Video Macro AUC (M)."""
    all_scores: list[np.ndarray] = []
    all_gt: list[np.ndarray] = []
    abn_scores: list[np.ndarray] = []
    abn_gt: list[np.ndarray] = []
    within_aucs: list[float] = []

    for p in preds:
        it: TestVideoItem = p["item"]
        sc_snip = score_fn(p)
        sc_frame = expand_snippet_scores(sc_snip, it.num_frames, snippet_len=snippet_len)
        gt = it.frame_gt
        all_scores.append(sc_frame)
        all_gt.append(gt)
        pos_cnt = int(gt.sum())
        if pos_cnt > 0:
            abn_scores.append(sc_frame)
            abn_gt.append(gt)
            if pos_cnt < len(gt):
                within_aucs.append(float(roc_auc_score(gt, sc_frame)) * 100.0)

    pooled = compute_coarse_metrics(np.concatenate(all_scores), np.concatenate(all_gt), return_curves=False)
    abn_pooled = compute_coarse_metrics(np.concatenate(abn_scores), np.concatenate(abn_gt), return_curves=False)
    return {
        "pooled_ap": round(float(pooled["ap"]), 2),
        "pooled_auc_A": round(float(pooled["roc_auc"]), 2),
        "abn_only_auc": round(float(abn_pooled["roc_auc"]), 2),
        "within_video_macro_auc_M": round(float(np.mean(within_aucs)), 2) if within_aucs else 0.0,
        "num_mixed_abn_videos": len(within_aucs),
    }


def eval_fine_setting(
    preds: list[dict[str, Any]],
    branch: str,
    num_classes: int,
    theta_v: float,
    theta_s: float | list[float],
    oic_alpha: float = 0.25,
    oic_gamma_v: float = 1.0,
    nms_iou: float = 0.5,
    smooth_win: int = 5,
    snippet_len: int = 16,
) -> dict[str, Any]:
    all_props: list[Proposal] = []
    all_gts: list[GTInterval] = []
    for p in preds:
        it: TestVideoItem = p["item"]
        props = generate_fine_proposals(
            video_id=it.video_id,
            p_f=p[branch],
            num_frames=it.num_frames,
            theta_v=theta_v,
            theta_s=theta_s,
            mil_k_divisor=16,
            oic_alpha=oic_alpha,
            oic_gamma_v=oic_gamma_v,
            nms_iou=nms_iou,
            snippet_len=snippet_len,
            smooth_win=smooth_win,
        )
        all_props.extend(props)
        all_gts.extend(it.gt_intervals)
    res = compute_detection_map(all_props, all_gts, num_anomaly_classes=num_classes - 1)
    return {
        "mAP@IoU": {k: round(float(v), 2) for k, v in res["mAP@IoU"].items()},
        "AVG": round(float(res["AVG"]), 2),
        "num_predictions": int(res["num_predictions"]),
    }


def diagnose_checkpoint(
    ckpt_path: Path,
    bundle: DatasetBundle,
    x_lang: torch.Tensor,
    x_aux: torch.Tensor,
    device: torch.device,
) -> dict[str, Any]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = LASVADConfig(**ckpt["config"])
    model = LASVAD(cfg, x_lang=x_lang, x_aux=x_aux).to(device)
    model.load_state_dict(ckpt["state_dict"])

    preds = collect_video_predictions(model, bundle.test_items, max_len=cfg.max_len, device=device)

    # 1. Coarse branch & RankAudit decomposition
    branch_fns = {
        "fused": lambda p: p["coarse_fused"],
        "q_b1": lambda p: p["q_b1"],
        "1-p_f[0]": lambda p: 1.0 - p["p_f"][:, 0],
        "1-q_m[0]": lambda p: 1.0 - p["q_m"][:, 0],
        "1-q_l[0]": lambda p: 1.0 - p["q_l"][:, 0],
    }
    if "q_a" in preds[0]:
        branch_fns["1-q_a[0]"] = lambda p: 1.0 - p["q_a"][:, 0]

    coarse_diag = {name: compute_rankaudit_coarse(preds, fn, snippet_len=cfg.snippet_len) for name, fn in branch_fns.items()}

    # Probability calibration stats across abnormal frames
    prob_stats = {}
    for bname in ("p_f", "q_m", "q_l", "q_a"):
        if bname not in preds[0]:
            continue
        abn_max = []
        nor_max = []
        for p in preds:
            it: TestVideoItem = p["item"]
            arr = p[bname][:, 1:].max(axis=-1)
            if it.label_vec[0] > 0.5:
                nor_max.append(arr)
            else:
                abn_max.append(arr)
        abn_cat = np.concatenate(abn_max)
        nor_cat = np.concatenate(nor_max)
        prob_stats[bname] = {
            "abn_vid_max_cls_mean": round(float(abn_cat.mean()), 4),
            "abn_vid_max_cls_p90": round(float(np.percentile(abn_cat, 90)), 4),
            "nor_vid_max_cls_mean": round(float(nor_cat.mean()), 4),
            "nor_vid_max_cls_p90": round(float(np.percentile(nor_cat, 90)), 4),
        }

    # 2. Fine-grained OIC-NMS diagnostic sweep
    multi_th_dense = [round(0.05 * i, 2) for i in range(1, 16)]  # 0.05..0.75
    multi_th_std = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5]
    fine_sweeps = {
        "default_single_th0.2_pf": eval_fine_setting(preds, "p_f", cfg.num_classes, 0.1, 0.2, 0.25, 1.0, 0.5, 5),
        "single_th0.2_smooth1_pf": eval_fine_setting(preds, "p_f", cfg.num_classes, 0.1, 0.2, 0.25, 1.0, 0.5, 1),
        "single_th0.15_pf": eval_fine_setting(preds, "p_f", cfg.num_classes, 0.1, 0.15, 0.25, 1.0, 0.5, 5),
        "single_th0.10_pf": eval_fine_setting(preds, "p_f", cfg.num_classes, 0.1, 0.10, 0.25, 1.0, 0.5, 5),
        "multi_th_std_nms0.5_pf": eval_fine_setting(preds, "p_f", cfg.num_classes, 0.1, multi_th_std, 0.25, 1.0, 0.5, 5),
        "multi_th_dense_nms0.7_pf": eval_fine_setting(preds, "p_f", cfg.num_classes, 0.05, multi_th_dense, 0.25, 1.0, 0.7, 5),
        "multi_th_std_smooth9_pf": eval_fine_setting(preds, "p_f", cfg.num_classes, 0.1, multi_th_std, 0.25, 1.0, 0.7, 9),
        "default_single_th0.2_qm": eval_fine_setting(preds, "q_m", cfg.num_classes, 0.1, 0.2, 0.25, 1.0, 0.5, 5),
        "default_single_th0.2_ql": eval_fine_setting(preds, "q_l", cfg.num_classes, 0.1, 0.2, 0.25, 1.0, 0.5, 5),
        "multi_th_std_nms0.7_qm": eval_fine_setting(preds, "q_m", cfg.num_classes, 0.05, multi_th_std, 0.25, 1.0, 0.7, 5),
        "multi_th_std_nms0.7_ql": eval_fine_setting(preds, "q_l", cfg.num_classes, 0.05, multi_th_std, 0.25, 1.0, 0.7, 5),
    }
    if "q_a" in preds[0]:
        fine_sweeps["default_single_th0.2_qa"] = eval_fine_setting(preds, "q_a", cfg.num_classes, 0.1, 0.2, 0.25, 1.0, 0.5, 5)
        fine_sweeps["multi_th_std_nms0.7_qa"] = eval_fine_setting(preds, "q_a", cfg.num_classes, 0.05, multi_th_std, 0.25, 1.0, 0.7, 5)

    return {
        "checkpoint": ckpt_path.name,
        "best_epoch": int(ckpt.get("best_epoch", -1)),
        "feature_bank_stats": feature_bank_stats(bundle),
        "coarse_rankaudit": coarse_diag,
        "branch_prob_stats": prob_stats,
        "fine_oic_nms_sweep": fine_sweeps,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Run fast post-hoc diagnostics on saved LAS-VAD checkpoints.")
    p.add_argument("--results-dir", type=Path, default=Path("las_vad/results"))
    p.add_argument(
        "--xd-clip-root",
        type=Path,
        default=Path(os.environ.get("XD_CLIP_ROOT", "data/xd_clip")),
    )
    p.add_argument(
        "--xd-i3d-root",
        type=Path,
        default=Path(os.environ.get("XD_I3D_ROOT", "data/xd_i3d")),
    )
    p.add_argument(
        "--xd-splits-dir",
        type=Path,
        default=Path(os.environ.get("XD_SPLITS_DIR", "data/xd_violence/official_splits")),
    )
    p.add_argument(
        "--ucf-bank-root",
        type=Path,
        default=Path(os.environ.get("UCF_BANK_ROOT", "data/ucf_i3d")),
    )
    p.add_argument(
        "--ucf-clip-root",
        type=Path,
        default=Path(os.environ.get("UCF_CLIP_ROOT", "data/ucf_clip")),
    )
    p.add_argument(
        "--ucf-splits-dir",
        type=Path,
        default=Path(os.environ.get("UCF_SPLITS_DIR", "data/ucf_crime/official_splits")),
    )
    p.add_argument(
        "--clip-ckpt",
        type=Path,
        default=Path(os.environ.get("CLIP_VIT_B16_CKPT", "weights/ViT-B-16.pt")),
    )
    p.add_argument(
        "--vadclip-src",
        type=Path,
        default=Path(os.environ.get("VADCLIP_SRC", "third_party/VadCLIP/src")),
    )
    p.add_argument(
        "--text-cache-dir",
        type=Path,
        default=Path(os.environ.get("LAS_VAD_TEXT_CACHE", "cache/text_embeddings")),
    )
    p.add_argument("--mem-frac", type=float, default=0.50)
    args = p.parse_args()

    env = configure_gpu_0(mem_frac=args.mem_frac, min_free_gib=5.0)
    device = torch.device(env["device"])
    print(f"Diagnostics starting on {env}", flush=True)

    main_dir = args.results_dir / "main"
    x_lang_xd, x_aux_xd = extract_or_load_clip_text_embeddings(
        "xd", "default_gpt4_style", args.clip_ckpt, args.vadclip_src, args.text_cache_dir, device="cpu"
    )
    x_lang_ucf, x_aux_ucf = extract_or_load_clip_text_embeddings(
        "ucf", "default_gpt4_style", args.clip_ckpt, args.vadclip_src, args.text_cache_dir, device="cpu"
    )

    out_all: dict[str, Any] = {}

    # 1. XD CLIP
    ckpt = main_dir / "xd_clip_full_best.pt"
    if ckpt.is_file():
        b = load_xd_dataset(args.xd_clip_root, args.xd_i3d_root, args.xd_splits_dir, backbone="clip", max_len=256)
        out_all["xd_clip_full"] = diagnose_checkpoint(ckpt, b, x_lang_xd, x_aux_xd, device)
        print("Diagnosed xd_clip_full", flush=True)
        del b

    # 2. XD I3D
    ckpt = main_dir / "xd_i3d_full_best.pt"
    if ckpt.is_file():
        b = load_xd_dataset(args.xd_clip_root, args.xd_i3d_root, args.xd_splits_dir, backbone="i3d", max_len=256, i3d_train_all_crops=False)
        out_all["xd_i3d_full"] = diagnose_checkpoint(ckpt, b, x_lang_xd, x_aux_xd, device)
        print("Diagnosed xd_i3d_full", flush=True)
        del b

    # 3. UCF CLIP
    ckpt = main_dir / "ucf_clip_full_best.pt"
    if ckpt.is_file():
        b = load_ucf_dataset(args.ucf_bank_root, args.ucf_splits_dir, backbone="clip", max_len=256, train_all_crops=False, ucf_clip_root=args.ucf_clip_root)
        out_all["ucf_clip_full"] = diagnose_checkpoint(ckpt, b, x_lang_ucf, x_aux_ucf, device)
        print("Diagnosed ucf_clip_full", flush=True)
        del b

    # 4. UCF I3D
    ckpt = main_dir / "ucf_i3d_full_best.pt"
    if ckpt.is_file():
        b = load_ucf_dataset(args.ucf_bank_root, args.ucf_splits_dir, backbone="i3d", max_len=256, train_all_crops=False)
        out_all["ucf_i3d_full"] = diagnose_checkpoint(ckpt, b, x_lang_ucf, x_aux_ucf, device)
        print("Diagnosed ucf_i3d_full", flush=True)
        del b

    out_path = args.results_dir / "posthoc_diagnostics.json"
    out_path.write_text(json.dumps(out_all, indent=2), encoding="utf-8")
    print(f"Saved diagnostics to {out_path}", flush=True)


if __name__ == "__main__":
    main()
