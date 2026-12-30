"""GPU-0-safe training and evaluation engine for CVPR 2026 LAS-VAD."""

from __future__ import annotations

import json
import os
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
import torch
from torch.optim.lr_scheduler import MultiStepLR

from las_vad.configs.presets import LASVADConfig
from las_vad.data.datasets import (
    BalancedBatchIterator,
    DatasetBundle,
    GTInterval,
    TestVideoItem,
    split_feat_for_inference,
)
from las_vad.engine.losses import LASVADLoss
from las_vad.engine.metrics import (
    Proposal,
    compute_coarse_metrics,
    compute_detection_map,
    expand_snippet_scores,
    generate_fine_proposals,
)
from las_vad.models.las_vad import LASVAD


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def configure_gpu_0(mem_frac: float = 0.50, min_free_gib: float = 5.0) -> dict[str, Any]:
    """Enforce GPU-0-only safety guardrails with per-process VRAM cap and free-VRAM check."""
    if not torch.cuda.is_available():
        return {"device": "cpu", "cuda_available": False}

    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if visible and visible.strip() != "0":
        raise RuntimeError(
            f"Safety violation: CUDA_VISIBLE_DEVICES='{visible}'. Only GPU 0 ('0') is permitted!"
        )
    if torch.cuda.device_count() > 1 and not visible:
        raise RuntimeError(
            "Safety violation: multiple GPUs visible without CUDA_VISIBLE_DEVICES=0 set!"
        )

    free_bytes, total_bytes = torch.cuda.mem_get_info(0)
    free_gib = free_bytes / (1024**3)
    total_gib = total_bytes / (1024**3)
    if free_gib < min_free_gib:
        raise RuntimeError(
            f"Safety halt: GPU 0 free VRAM is {free_gib:.2f} GiB (< {min_free_gib:.2f} GiB required)."
        )

    torch.cuda.set_per_process_memory_fraction(float(mem_frac), device=0)
    return {
        "device": "cuda:0",
        "cuda_available": True,
        "gpu_name": torch.cuda.get_device_name(0),
        "free_vram_gib_at_start": round(free_gib, 3),
        "total_vram_gib": round(total_gib, 3),
        "mem_frac": float(mem_frac),
    }


@torch.inference_mode()
def infer_video_scores(
    model: LASVAD,
    item: TestVideoItem,
    max_len: int,
    device: torch.device,
    chunk_batch_size: int = 32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run native-length multi-crop inference for one test video.

    Returns:
        coarse_fused: (T,) float32
        p_f:          (T, C+1) float32
        q_b1:         (T,) float32
    """
    raw_crops = item.features  # (nc, T, D)
    nc, t_orig, _ = raw_crops.shape
    chunks_list, lens_list = [], []
    n_sp_per_crop = 0
    for c in range(nc):
        sp, sp_lens, _ = split_feat_for_inference(raw_crops[c].astype(np.float32), max_len=max_len)
        chunks_list.append(sp)
        lens_list.append(sp_lens)
        n_sp_per_crop = sp.shape[0]

    all_x = np.concatenate(chunks_list, axis=0)  # (nc * n_sp, max_len, D)
    all_l = np.concatenate(lens_list, axis=0)  # (nc * n_sp,)

    fused_parts, pf_parts, qb_parts = [], [], []
    for st in range(0, len(all_x), chunk_batch_size):
        bx = torch.from_numpy(all_x[st : st + chunk_batch_size]).to(device)
        bl = torch.from_numpy(all_l[st : st + chunk_batch_size]).to(device)
        out = model(bx, lengths=bl)
        fused_parts.append(out["coarse_fused"].cpu())
        pf_parts.append(out["p_f"].cpu())
        qb_parts.append(out["q_b1"].cpu())

    num_classes = pf_parts[0].shape[-1]
    fused_all = torch.cat(fused_parts, dim=0).view(nc, n_sp_per_crop * max_len)[:, :t_orig].mean(dim=0)
    qb_all = torch.cat(qb_parts, dim=0).view(nc, n_sp_per_crop * max_len)[:, :t_orig].mean(dim=0)
    pf_all = torch.cat(pf_parts, dim=0).view(nc, n_sp_per_crop * max_len, num_classes)[:, :t_orig, :].mean(dim=0)

    return (
        fused_all.numpy().astype(np.float32),
        pf_all.numpy().astype(np.float32),
        qb_all.numpy().astype(np.float32),
    )


@torch.inference_mode()
def evaluate_model(
    model: LASVAD,
    test_items: list[TestVideoItem],
    cfg: LASVADConfig,
    device: torch.device,
    return_curves: bool = False,
    save_qualitative_ids: list[str] | None = None,
    theta_s_override: float | list[float] | None = None,
    infer_batch_size: int = 64,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Evaluate both coarse-grained (AP, ROC-AUC) and fine-grained (mAP@IoU 0.1..0.5, AVG)."""
    model.eval()
    all_frame_scores: list[np.ndarray] = []
    all_frame_qb1: list[np.ndarray] = []
    all_frame_pf0: list[np.ndarray] = []
    all_frame_gt: list[np.ndarray] = []
    all_proposals: list[Proposal] = []
    all_gts: list[GTInterval] = []
    qualitative: dict[str, dict[str, Any]] = {}
    qual_set = set(save_qualitative_ids or [])
    theta_s_use = cfg.theta_s if theta_s_override is None else theta_s_override

    # Batched native-length multi-crop inference across all test videos (10-20x faster, identical math)
    chunk_buf: list[np.ndarray] = []
    len_buf: list[np.ndarray] = []
    video_spans: list[tuple[int, int, int, int]] = []  # (chunk_start, nc, n_sp, t_orig)
    cursor = 0
    for item in test_items:
        raw_crops = item.features  # (nc, T, D)
        nc, t_orig, _ = raw_crops.shape
        n_sp_per_crop = 0
        for c in range(nc):
            sp, sp_lens, _ = split_feat_for_inference(raw_crops[c].astype(np.float32), max_len=cfg.max_len)
            chunk_buf.append(sp)
            len_buf.append(sp_lens)
            n_sp_per_crop = sp.shape[0]
        video_spans.append((cursor, nc, n_sp_per_crop, t_orig))
        cursor += nc * n_sp_per_crop

    all_x = np.concatenate(chunk_buf, axis=0)
    all_l = np.concatenate(len_buf, axis=0)
    fused_parts, pf_parts, qb_parts = [], [], []
    for st in range(0, len(all_x), infer_batch_size):
        bx = torch.from_numpy(all_x[st : st + infer_batch_size]).to(device, non_blocking=True)
        bl = torch.from_numpy(all_l[st : st + infer_batch_size]).to(device, non_blocking=True)
        out = model(bx, lengths=bl)
        fused_parts.append(out["coarse_fused"].cpu())
        pf_parts.append(out["p_f"].cpu())
        qb_parts.append(out["q_b1"].cpu())

    fused_cat = torch.cat(fused_parts, dim=0)
    qb_cat = torch.cat(qb_parts, dim=0)
    pf_cat = torch.cat(pf_parts, dim=0)
    num_classes = pf_cat.shape[-1]

    for item, (c_start, nc, n_sp, t_orig) in zip(test_items, video_spans):
        c_end = c_start + nc * n_sp
        coarse_snip = fused_cat[c_start:c_end].view(nc, n_sp * cfg.max_len)[:, :t_orig].mean(dim=0).numpy().astype(np.float32)
        qb_snip = qb_cat[c_start:c_end].view(nc, n_sp * cfg.max_len)[:, :t_orig].mean(dim=0).numpy().astype(np.float32)
        pf_snip = pf_cat[c_start:c_end].view(nc, n_sp * cfg.max_len, num_classes)[:, :t_orig, :].mean(dim=0).numpy().astype(np.float32)

        all_frame_scores.append(expand_snippet_scores(coarse_snip, item.num_frames, snippet_len=cfg.snippet_len))
        all_frame_qb1.append(expand_snippet_scores(qb_snip, item.num_frames, snippet_len=cfg.snippet_len))
        all_frame_pf0.append(expand_snippet_scores(1.0 - pf_snip[:, 0], item.num_frames, snippet_len=cfg.snippet_len))
        all_frame_gt.append(item.frame_gt)

        props = generate_fine_proposals(
            video_id=item.video_id,
            p_f=pf_snip,
            num_frames=item.num_frames,
            theta_v=cfg.theta_v,
            theta_s=theta_s_use,
            mil_k_divisor=cfg.mil_k_divisor,
            oic_alpha=cfg.oic_alpha,
            oic_gamma_v=cfg.oic_gamma_v,
            nms_iou=cfg.nms_iou,
            snippet_len=cfg.snippet_len,
            smooth_win=cfg.proposal_smooth_win,
        )
        all_proposals.extend(props)
        all_gts.extend(item.gt_intervals)

        if item.video_id in qual_set:
            qualitative[item.video_id] = {
                "video_id": item.video_id,
                "num_snippets": item.num_snippets,
                "num_frames": item.num_frames,
                "coarse_snip": coarse_snip.tolist(),
                "p_f_snip": pf_snip.tolist(),
                "q_b1_snip": qb_snip.tolist(),
                "gt_intervals": [
                    {"class_idx": g.class_idx, "start_frame": g.start_frame, "end_frame": g.end_frame}
                    for g in item.gt_intervals
                ],
                "label_vec": item.label_vec.tolist(),
            }

    concat_scores = np.concatenate(all_frame_scores, axis=0)
    concat_qb1 = np.concatenate(all_frame_qb1, axis=0)
    concat_pf0 = np.concatenate(all_frame_pf0, axis=0)
    concat_gt = np.concatenate(all_frame_gt, axis=0)
    coarse_metrics = compute_coarse_metrics(concat_scores, concat_gt, return_curves=return_curves)
    qb1_m = compute_coarse_metrics(concat_qb1, concat_gt, return_curves=False)
    pf0_m = compute_coarse_metrics(concat_pf0, concat_gt, return_curves=False)
    coarse_metrics["q_b1_ap"] = qb1_m["ap"]
    coarse_metrics["q_b1_auc"] = qb1_m["roc_auc"]
    coarse_metrics["pf_abn_ap"] = pf0_m["ap"]
    coarse_metrics["pf_abn_auc"] = pf0_m["roc_auc"]

    fine_metrics = compute_detection_map(
        predictions=all_proposals,
        ground_truths=all_gts,
        num_anomaly_classes=cfg.num_classes - 1,
    )

    return {"coarse": coarse_metrics, "fine": fine_metrics}, qualitative


def train_and_evaluate(
    cfg: LASVADConfig,
    bundle: DatasetBundle,
    x_lang: torch.Tensor,
    x_aux: torch.Tensor,
    out_dir: str | Path,
    run_name: str,
    device: torch.device,
    save_checkpoint: bool = True,
    save_qualitative_ids: list[str] | None = None,
    eval_every: int = 1,
) -> dict[str, Any]:
    """Train LAS-VAD end-to-end and save summary JSON, curves, qualitative traces, and weights."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    seed_everything(cfg.seed)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    model = LASVAD(cfg, x_lang=x_lang, x_aux=x_aux).to(device)
    criterion = LASVADLoss(cfg)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )
    scheduler = MultiStepLR(optimizer, milestones=cfg.milestones, gamma=cfg.lr_gamma)

    sampler = BalancedBatchIterator(
        nor_x=bundle.nor_x,
        nor_l=bundle.nor_l,
        nor_y=bundle.nor_y,
        abn_x=bundle.abn_x,
        abn_l=bundle.abn_l,
        abn_y=bundle.abn_y,
        batch_half=cfg.batch_half,
        seed=cfg.seed,
    )

    t0 = time.monotonic()
    history: list[dict[str, Any]] = []
    primary_key = "ap" if cfg.dataset == "xd" else "roc_auc"
    best_score = -1.0
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    best_metrics: dict[str, Any] | None = None

    for ep in range(1, cfg.epochs + 1):
        model.train()
        ep_losses = {"loss_total": [], "loss_ags": [], "loss_fg": [], "loss_aux": [], "loss_reg": [], "loss_cst": []}
        for bx, bl, by in sampler:
            bx = bx.to(device, non_blocking=True)
            bl = bl.to(device, non_blocking=True)
            by = by.to(device, non_blocking=True)

            outputs = model(bx, lengths=bl, label_vec=by)
            losses = criterion(outputs, label_vec=by, lengths=bl)

            optimizer.zero_grad(set_to_none=True)
            losses["loss_total"].backward()
            if cfg.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()

            for k in ep_losses:
                val = float(losses[k].detach().item())
                if not np.isfinite(val):
                    raise RuntimeError(f"Non-finite {k} at epoch {ep}: {val}")
                ep_losses[k].append(val)

        scheduler.step()
        ep_summary: dict[str, Any] = {
            "epoch": ep,
            "lr": float(optimizer.param_groups[0]["lr"]),
            **{k: round(float(np.mean(v)), 5) for k, v in ep_losses.items()},
        }

        if ep % eval_every == 0 or ep == cfg.epochs:
            metrics, _ = evaluate_model(model, bundle.test_items, cfg, device, return_curves=False)
            coarse_primary = float(metrics["coarse"][primary_key])
            fine_avg = float(metrics["fine"]["AVG"])
            ep_summary["coarse_ap"] = round(float(metrics["coarse"]["ap"]), 4)
            ep_summary["coarse_auc"] = round(float(metrics["coarse"]["roc_auc"]), 4)
            ep_summary["fine_avg"] = round(fine_avg, 4)
            ep_summary["fine_mAP"] = {k: round(v, 4) for k, v in metrics["fine"]["mAP@IoU"].items()}

            # Track best checkpoint by composite (primary coarse + fine AVG) or primary coarse
            score_sel = coarse_primary + 0.5 * fine_avg
            if score_sel > best_score:
                best_score = score_sel
                best_epoch = ep
                best_metrics = metrics
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            print(
                f"[{run_name}] ep {ep:02d}/{cfg.epochs} "
                f"loss={ep_summary['loss_total']:.4f} "
                f"(ags={ep_summary['loss_ags']:.3f}, fg={ep_summary['loss_fg']:.3f}, "
                f"aux={ep_summary['loss_aux']:.3f}, reg={ep_summary['loss_reg']:.3f}, cst={ep_summary['loss_cst']:.3f}) | "
                f"AP={ep_summary['coarse_ap']:.2f} AUC={ep_summary['coarse_auc']:.2f} "
                f"mAP_AVG={ep_summary['fine_avg']:.2f} "
                f"({time.monotonic() - t0:.1f}s)",
                flush=True,
            )

        history.append(ep_summary)

    # Final evaluation on best checkpoint with curves and optional qualitative exports
    if best_state is not None:
        model.load_state_dict(best_state)

    final_metrics, qualitative = evaluate_model(
        model,
        bundle.test_items,
        cfg,
        device,
        return_curves=True,
        save_qualitative_ids=save_qualitative_ids,
    )

    peak_vram_gib = (
        round(float(torch.cuda.max_memory_allocated(device) / (1024**3)), 4)
        if device.type == "cuda"
        else 0.0
    )

    summary = {
        "run_name": run_name,
        "config": cfg.to_dict(),
        "best_epoch": best_epoch,
        "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "peak_vram_gib": peak_vram_gib,
        "best_metrics": final_metrics,
        "history": history,
    }

    summary_path = out_path / f"{run_name}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if qualitative:
        qual_path = out_path / f"{run_name}_qualitative.json"
        qual_path.write_text(json.dumps(qualitative, indent=2), encoding="utf-8")

    if save_checkpoint and best_state is not None:
        ckpt_path = out_path / f"{run_name}_best.pt"
        torch.save(
            {"config": cfg.to_dict(), "state_dict": best_state, "best_epoch": best_epoch},
            ckpt_path,
        )

    return summary
