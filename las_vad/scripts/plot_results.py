"""Generate publication-quality matplotlib figures from LAS-VAD Stage 3 summary artifacts.

Outputs (saved under <out_dir>/plots/):
  1. roc_pr_curves.png       - Coarse-grained ROC & PR curves for XD-Violence and UCF-Crime (CLIP & I3D)
  2. ablation_comparison.png - Table 5 component ablations, Fig. 2 ACC vs K-Means, Table 6 LLM comparison
  3. qualitative_iam.png     - Fig. 3 style fine-grained score curves: w/o IAM vs w/ IAM on XD test videos
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from las_vad.configs.presets import XD_CLASS_NAMES


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def plot_roc_pr_curves(results_dir: Path, plots_dir: Path) -> Path | None:
    main_dir = results_dir / "main"
    specs = [
        ("xd_clip_full", "XD-Violence (CLIP)"),
        ("xd_i3d_full", "XD-Violence (I3D)"),
        ("ucf_clip_full", "UCF-Crime (CLIP)"),
        ("ucf_i3d_full", "UCF-Crime (I3D)"),
    ]
    loaded = []
    for key, label in specs:
        data = _load_json(main_dir / f"{key}_summary.json")
        if data is not None:
            loaded.append((key, label, data))
    if not loaded:
        return None

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=150)
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

    for (key, label, data), col in zip(loaded, colors):
        c = data["best_metrics"]["coarse"]
        roc = c.get("roc_curve")
        pr = c.get("pr_curve")
        if roc:
            axes[0].plot(
                roc["fpr"],
                roc["tpr"],
                color=col,
                lw=2.0,
                label=f"{label} (AUC={c['roc_auc']:.2f}%)",
            )
        if pr:
            axes[1].plot(
                pr["recall"],
                pr["precision"],
                color=col,
                lw=2.0,
                label=f"{label} (AP={c['ap']:.2f}%)",
            )

    axes[0].plot([0, 1], [0, 1], "--", color="gray", lw=1.0, alpha=0.6)
    axes[0].set_title("Coarse-Grained ROC Curves (LAS-VAD)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="lower right", fontsize=9)

    axes[1].set_title("Coarse-Grained Precision-Recall Curves (LAS-VAD)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="lower left", fontsize=9)

    fig.tight_layout()
    out_path = plots_dir / "roc_pr_curves.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_ablation_comparison(results_dir: Path, plots_dir: Path) -> Path | None:
    ab_dir = results_dir / "ablations"
    main_dir = results_dir / "main"

    # Panel 1: Component ablations (Table 5)
    comp_specs = [
        ("Base", ab_dir / "xd_clip_ab_base_summary.json"),
        ("+AAT", ab_dir / "xd_clip_ab_aat_summary.json"),
        ("+ACC", ab_dir / "xd_clip_ab_acc_summary.json"),
        ("+IAM", ab_dir / "xd_clip_ab_iam_summary.json"),
        ("+AAT+ACC", ab_dir / "xd_clip_ab_aat_acc_summary.json"),
        ("+ACC+IAM", ab_dir / "xd_clip_ab_acc_iam_summary.json"),
        ("Full LAS-VAD", main_dir / "xd_clip_full_summary.json"),
    ]
    comp_labels, comp_ap, comp_map = [], [], []
    for lbl, p in comp_specs:
        d = _load_json(p)
        if d is not None:
            comp_labels.append(lbl)
            comp_ap.append(float(d["best_metrics"]["coarse"]["ap"]))
            comp_map.append(float(d["best_metrics"]["fine"]["AVG"]))

    # Panel 2: ACC (DFS) vs K-Means(k=r) + GPT-4 vs DeepSeek-V3
    full_d = _load_json(main_dir / "xd_clip_full_summary.json")
    km_d = _load_json(ab_dir / "xd_clip_ab_kmeans_summary.json")
    ds_d = _load_json(ab_dir / "xd_clip_ab_deepseek_summary.json")

    if not comp_labels:
        return None

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), dpi=150)

    x = np.arange(len(comp_labels))
    w = 0.36
    b1 = axes[0].bar(x - w / 2, comp_ap, width=w, label="Coarse AP (%)", color="#4c78a8")
    b2 = axes[0].bar(x + w / 2, comp_map, width=w, label="Fine mAP AVG (%)", color="#f58518")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[0].text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.6,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(comp_labels, rotation=20, ha="right", fontsize=9)
    axes[0].set_ylabel("Score (%)")
    axes[0].set_title("Table 5 Component Ablations on XD-Violence (CLIP)", fontsize=11, fontweight="bold")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=9)
    axes[0].set_ylim(0, max(comp_ap + [95.0]) + 8.0)

    # Panel 2: mAP@IoU comparison across ACC(DFS), K-Means(k=r), DeepSeek-V3
    ious = ["0.1", "0.2", "0.3", "0.4", "0.5", "AVG"]
    xi = np.arange(len(ious))
    series = []
    if km_d is not None:
        m = km_d["best_metrics"]["fine"]["mAP@IoU"]
        series.append(("K-Means (k=r)", [m[k] for k in ious[:-1]] + [km_d["best_metrics"]["fine"]["AVG"]], "#72b7b2"))
    if ds_d is not None:
        m = ds_d["best_metrics"]["fine"]["mAP@IoU"]
        series.append(("DeepSeek-V3 Attrs", [m[k] for k in ious[:-1]] + [ds_d["best_metrics"]["fine"]["AVG"]], "#e45756"))
    if full_d is not None:
        m = full_d["best_metrics"]["fine"]["mAP@IoU"]
        series.append(("Full LAS-VAD (ACC + GPT-4)", [m[k] for k in ious[:-1]] + [full_d["best_metrics"]["fine"]["AVG"]], "#f58518"))

    bw = 0.25
    offset0 = -bw * (len(series) - 1) / 2.0
    for idx_s, (slbl, vals, scol) in enumerate(series):
        bars = axes[1].bar(xi + offset0 + idx_s * bw, vals, width=bw, label=slbl, color=scol)
        for bar in bars:
            h = bar.get_height()
            axes[1].text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.4,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=7,
            )

    axes[1].set_xticks(xi)
    axes[1].set_xticklabels([f"IoU@{k}" if k != "AVG" else "AVG" for k in ious], fontsize=9)
    axes[1].set_ylabel("mAP (%)")
    axes[1].set_title("Fig. 2 (ACC vs K-Means) & Table 6 (LLM Sensitivity)", fontsize=11, fontweight="bold")
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend(fontsize=8.5)

    fig.tight_layout()
    out_path = plots_dir / "ablation_comparison.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_qualitative_iam(results_dir: Path, plots_dir: Path) -> Path | None:
    wo_path = results_dir / "ablations" / "xd_clip_ab_aat_acc_qualitative.json"
    w_path = results_dir / "main" / "xd_clip_full_qualitative.json"
    wo_data = _load_json(wo_path)
    w_data = _load_json(w_path)
    if not wo_data or not w_data:
        return None

    common_ids = [vid for vid in w_data.keys() if vid in wo_data]
    if not common_ids:
        return None

    n_cols = len(common_ids)
    fig, axes = plt.subplots(2, n_cols, figsize=(7 * n_cols, 6), dpi=150, squeeze=False)
    cls_colors = ["#7f7f7f", "#d62728", "#1f77b4", "#2ca02c", "#9467bd", "#8c564b", "#ff7f0e"]

    for col_idx, vid in enumerate(common_ids):
        for row_idx, (title_prefix, qmap) in enumerate([("w/o IAM (+AAT+ACC)", wo_data), ("w/ IAM (Full LAS-VAD)", w_data)]):
            ax = axes[row_idx][col_idx]
            entry = qmap[vid]
            pf = np.asarray(entry["p_f_snip"], dtype=np.float32)  # (T, 7)
            t_len = pf.shape[0]
            frames_x = np.arange(t_len) * 16

            # Shade ground-truth anomaly intervals
            gt_cls_names = set()
            for iv in entry["gt_intervals"]:
                ax.axvspan(iv["start_frame"], iv["end_frame"], color="#ffcccc", alpha=0.55)
                if 0 <= iv["class_idx"] < len(XD_CLASS_NAMES):
                    gt_cls_names.add(XD_CLASS_NAMES[iv["class_idx"]])

            for c in range(1, min(pf.shape[1], len(XD_CLASS_NAMES))):
                ax.plot(
                    frames_x,
                    pf[:, c],
                    label=XD_CLASS_NAMES[c],
                    color=cls_colors[c],
                    lw=1.8 if XD_CLASS_NAMES[c] in gt_cls_names else 1.0,
                    alpha=0.95 if XD_CLASS_NAMES[c] in gt_cls_names else 0.45,
                )

            ax.set_ylim(-0.02, 1.05)
            ax.set_xlim(0, max(1, entry["num_frames"]))
            ax.set_ylabel("Class Score")
            if row_idx == 1:
                ax.set_xlabel("Frame Index")
            gt_tag = ", ".join(sorted(gt_cls_names)) or "anomaly"
            short_vid = vid[:38] + ("..." if len(vid) > 38 else "")
            ax.set_title(f"{title_prefix} | GT: {gt_tag}\n{short_vid}", fontsize=9.5, fontweight="bold")
            ax.grid(True, alpha=0.25)
            if row_idx == 0 and col_idx == n_cols - 1:
                ax.legend(loc="upper right", fontsize=7.5, ncol=2)

    fig.tight_layout()
    out_path = plots_dir / "qualitative_iam.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_diagnostics(results_dir: Path, plots_dir: Path) -> Path | None:
    """Plot RankAudit (Pooled A vs Within-Video M) & OIC-NMS fine-mAP calibration diagnostics."""
    diag = _load_json(results_dir / "posthoc_diagnostics.json")
    if not diag:
        return None

    run_specs = [
        ("xd_clip_full", "XD (CLIP)"),
        ("xd_i3d_full", "XD (I3D)"),
        ("ucf_clip_full", "UCF (CLIP)"),
        ("ucf_i3d_full", "UCF (I3D)"),
    ]
    present = [(k, lbl) for k, lbl in run_specs if k in diag]
    if not present:
        return None

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), dpi=150)

    # Left panel: RankAudit Pooled AUC (A), Abnormal-only AUC, Within-video Macro AUC (M)
    x = np.arange(len(present))
    w = 0.25
    vals_a = [diag[k]["coarse_rankaudit"]["fused"]["pooled_auc_A"] for k, _ in present]
    vals_abn = [diag[k]["coarse_rankaudit"]["fused"]["abn_only_auc"] for k, _ in present]
    vals_m = [diag[k]["coarse_rankaudit"]["fused"]["within_video_macro_auc_M"] for k, _ in present]
    vals_m_iam = [diag[k]["coarse_rankaudit"]["1-q_a[0]"]["within_video_macro_auc_M"] for k, _ in present]

    b1 = axes[0].bar(x - 1.5 * w / 1.2, vals_a, width=w * 0.85, label="Pooled AUC (A)", color="#4c78a8")
    b2 = axes[0].bar(x - 0.5 * w / 1.2, vals_abn, width=w * 0.85, label="Abnormal-Only AUC", color="#72b7b2")
    b3 = axes[0].bar(x + 0.5 * w / 1.2, vals_m, width=w * 0.85, label="Within-Video Macro AUC (M, Fused)", color="#f58518")
    b4 = axes[0].bar(x + 1.5 * w / 1.2, vals_m_iam, width=w * 0.85, label="Within-Video Macro AUC (M, IAM q_a)", color="#e45756")
    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.1f}", ha="center", va="bottom", fontsize=7)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([lbl for _, lbl in present], fontsize=9.5)
    axes[0].set_ylabel("ROC-AUC (%)")
    axes[0].set_ylim(50, 105)
    axes[0].set_title("RankAudit Decomposition: Pooled (A) vs. Within-Video (M)", fontsize=11, fontweight="bold")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend(loc="upper right", fontsize=7.8)

    # Right panel: Fine-grained OIC-NMS post-hoc protocol sensitivity
    v_nosm = [diag[k]["fine_oic_nms_sweep"]["single_th0.2_smooth1_pf"]["AVG"] for k, _ in present]
    v_def = [diag[k]["fine_oic_nms_sweep"]["default_single_th0.2_pf"]["AVG"] for k, _ in present]
    v_multi = [
        max(
            diag[k]["fine_oic_nms_sweep"]["multi_th_std_nms0.5_pf"]["AVG"],
            diag[k]["fine_oic_nms_sweep"]["multi_th_std_smooth9_pf"]["AVG"],
            diag[k]["fine_oic_nms_sweep"]["single_th0.15_pf"]["AVG"],
        )
        for k, _ in present
    ]
    bw = 0.25
    c1 = axes[1].bar(x - bw, v_nosm, width=bw, label="Single th=0.2 (No Smooth)", color="#b279a2")
    c2 = axes[1].bar(x, v_def, width=bw, label="Single th=0.2 (Smooth=5, Default)", color="#4c78a8")
    c3 = axes[1].bar(x + bw, v_multi, width=bw, label="Calibrated OIC-NMS (Best Post-Hoc)", color="#54a24b")
    for bars in (c1, c2, c3):
        for bar in bars:
            h = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, h + 0.4, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([lbl for _, lbl in present], fontsize=9.5)
    axes[1].set_ylabel("Fine-Grained mAP AVG (%)")
    axes[1].set_ylim(0, max(v_multi) + 5.5)
    axes[1].set_title("Fine-Grained OIC-NMS Protocol Sensitivity (Post-Hoc)", fontsize=11, fontweight="bold")
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend(loc="upper right", fontsize=8.5)

    fig.tight_layout()
    out_path = plots_dir / "diagnostics_rankaudit_oic.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    p = argparse.ArgumentParser(description="Plot LAS-VAD reproduction curves and ablations.")
    p.add_argument("--results-dir", type=Path, required=True)
    p.add_argument("--plots-dir", type=Path, default=None)
    args = p.parse_args()

    plots_dir = args.plots_dir if args.plots_dir is not None else (args.results_dir / "plots")
    plots_dir.mkdir(parents=True, exist_ok=True)

    p1 = plot_roc_pr_curves(args.results_dir, plots_dir)
    p2 = plot_ablation_comparison(args.results_dir, plots_dir)
    p3 = plot_qualitative_iam(args.results_dir, plots_dir)
    p4 = plot_diagnostics(args.results_dir, plots_dir)
    print(f"Generated plots: {[str(x) for x in (p1, p2, p3, p4) if x is not None]}")


if __name__ == "__main__":
    main()
