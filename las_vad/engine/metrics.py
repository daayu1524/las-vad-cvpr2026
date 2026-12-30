"""Coarse-grained (ROC-AUC, AP) and Fine-grained (AutoLoc OIC + NMS + mAP@IoU) metrics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from las_vad.data.datasets import GTInterval


@dataclass
class Proposal:
    video_id: str
    class_idx: int  # 1..C
    start_frame: int
    end_frame: int
    score: float


def expand_snippet_scores(
    snippet_scores: np.ndarray,
    target_frames: int,
    snippet_len: int = 16,
) -> np.ndarray:
    """Repeat snippet scores by snippet_len and align cleanly to target_frames."""
    rep = np.repeat(np.asarray(snippet_scores, dtype=np.float32), snippet_len)
    if len(rep) >= target_frames:
        return rep[:target_frames]
    out = np.empty(target_frames, dtype=np.float32)
    out[: len(rep)] = rep
    out[len(rep) :] = rep[-1] if len(rep) > 0 else 0.0
    return out


def compute_coarse_metrics(
    frame_scores: np.ndarray,
    frame_gt: np.ndarray,
    return_curves: bool = False,
) -> dict[str, object]:
    """Compute frame-level ROC-AUC and Average Precision (AP)."""
    y_true = np.asarray(frame_gt, dtype=np.int32)
    y_score = np.asarray(frame_scores, dtype=np.float64)
    auc = float(roc_auc_score(y_true, y_score))
    ap = float(average_precision_score(y_true, y_score))
    res: dict[str, object] = {
        "roc_auc": auc * 100.0,
        "ap": ap * 100.0,
    }
    if return_curves:
        fpr, tpr, _ = roc_curve(y_true, y_score)
        prec, rec, _ = precision_recall_curve(y_true, y_score)
        # Downsample curves for lightweight JSON/plotting storage
        max_pts = 500
        if len(fpr) > max_pts:
            idx = np.linspace(0, len(fpr) - 1, max_pts, dtype=np.int64)
            fpr, tpr = fpr[idx], tpr[idx]
        if len(rec) > max_pts:
            idx = np.linspace(0, len(rec) - 1, max_pts, dtype=np.int64)
            prec, rec = prec[idx], rec[idx]
        res["roc_curve"] = {"fpr": fpr.tolist(), "tpr": tpr.tolist()}
        res["pr_curve"] = {"recall": rec.tolist(), "precision": prec.tolist()}
    return res


def temporal_iou_1d(s1: float, e1: float, s2: float, e2: float) -> float:
    inter = max(0.0, min(e1, e2) - max(s1, s2))
    union = max(e1, e2) - min(s1, s2)
    return float(inter / union) if union > 0.0 else 0.0


def temporal_nms_1d(proposals: list[Proposal], iou_thresh: float = 0.5) -> list[Proposal]:
    """Class-wise temporal 1D Non-Maximum Suppression."""
    if not proposals:
        return []
    by_class: dict[int, list[Proposal]] = {}
    for p in proposals:
        by_class.setdefault(p.class_idx, []).append(p)

    kept: list[Proposal] = []
    for cls_idx, items in by_class.items():
        items_sorted = sorted(items, key=lambda x: x.score, reverse=True)
        cls_kept: list[Proposal] = []
        for cand in items_sorted:
            if all(
                temporal_iou_1d(cand.start_frame, cand.end_frame, k.start_frame, k.end_frame) <= iou_thresh
                for k in cls_kept
            ):
                cls_kept.append(cand)
        kept.extend(cls_kept)
    return kept


def _extract_contiguous_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return half-open [start, end) snippet index pairs where mask is True."""
    runs: list[tuple[int, int]] = []
    n = len(mask)
    i = 0
    while i < n:
        if mask[i]:
            j = i + 1
            while j < n and mask[j]:
                j += 1
            runs.append((i, j))
            i = j
        else:
            i += 1
    return runs


def _smooth_1d(curve: np.ndarray, win: int) -> np.ndarray:
    """Centered moving-average temporal smoothing with reflect edge padding."""
    if win <= 1 or len(curve) <= 1:
        return curve
    w = min(int(win), len(curve))
    if w % 2 == 0:
        w = max(1, w - 1)
    if w <= 1:
        return curve
    pad = w // 2
    padded = np.pad(curve, (pad, pad), mode="edge")
    kernel = np.ones(w, dtype=np.float32) / float(w)
    return np.convolve(padded, kernel, mode="valid").astype(np.float32)


def generate_fine_proposals(
    video_id: str,
    p_f: np.ndarray,
    num_frames: int,
    theta_v: float = 0.1,
    theta_s: float | Iterable[float] = 0.2,
    mil_k_divisor: int = 16,
    oic_alpha: float = 0.25,
    oic_gamma_v: float = 0.2,
    nms_iou: float = 0.5,
    snippet_len: int = 16,
    smooth_win: int = 1,
) -> list[Proposal]:
    """Two-step thresholding + AutoLoc Outer-Inner Contrast (OIC) + temporal NMS (Sec 3.4).

    Args:
        video_id: video identifier
        p_f: (T, C+1) snippet-level fine-grained probabilities (col 0 = normal)
        num_frames: native frame count of the video
        theta_v: video-level class retention threshold (paper: 0.1)
        theta_s: snippet-level threshold(s) (paper: 0.2; also supports iterable of thresholds)
        smooth_win: optional centered moving-average window (1 disables smoothing)
    """
    t_len, num_classes = p_f.shape
    if t_len == 0 or num_classes <= 1:
        return []

    k_val = max(t_len // max(1, mil_k_divisor), 1)
    k_val = min(k_val, t_len)

    # Video-level top-K score per class (Eq. 4)
    sorted_pf = np.sort(p_f, axis=0)
    p_v = sorted_pf[-k_val:, :].mean(axis=0)  # (C+1,)

    thresh_list = [float(theta_s)] if isinstance(theta_s, (int, float)) else [float(x) for x in theta_s]
    raw_proposals: list[Proposal] = []

    for c in range(1, num_classes):
        if float(p_v[c]) <= theta_v:
            continue
        cls_curve = _smooth_1d(p_f[:, c], smooth_win)
        for th in thresh_list:
            runs = _extract_contiguous_runs(cls_curve > th)
            for s_snip, e_snip in runs:
                seg_len = e_snip - s_snip
                inner = float(cls_curve[s_snip:e_snip].mean())
                pad = max(1, int(round(oic_alpha * seg_len)))
                outer_left = cls_curve[max(0, s_snip - pad) : s_snip]
                outer_right = cls_curve[e_snip : min(t_len, e_snip + pad)]
                if len(outer_left) + len(outer_right) > 0:
                    outer = float(np.concatenate([outer_left, outer_right]).mean())
                else:
                    outer = 0.0
                # AutoLoc Outer-Inner Contrast + video confidence term
                oic_score = inner - outer + oic_gamma_v * float(p_v[c])

                s_frame = max(0, s_snip * snippet_len)
                e_frame = min(num_frames, e_snip * snippet_len)
                if e_frame > s_frame:
                    raw_proposals.append(
                        Proposal(
                            video_id=video_id,
                            class_idx=c,
                            start_frame=s_frame,
                            end_frame=e_frame,
                            score=oic_score,
                        )
                    )

    return temporal_nms_1d(raw_proposals, iou_thresh=nms_iou)


def _compute_ap_voc(rec: np.ndarray, prec: np.ndarray) -> float:
    """Standard exact area-under-precision-recall-envelope AP (ActivityNet / THUMOS / VadCLIP)."""
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def compute_detection_map(
    predictions: list[Proposal],
    ground_truths: list[GTInterval],
    num_anomaly_classes: int,
    iou_thresholds: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5),
) -> dict[str, object]:
    """Compute per-class AP and mAP@IoU across thresholds {0.1..0.5} and AVG (in %)."""
    gt_by_cls_vid: dict[tuple[int, str], list[tuple[int, int]]] = {}
    gt_count_by_cls: dict[int, int] = {c: 0 for c in range(1, num_anomaly_classes + 1)}

    for gt in ground_truths:
        gt_by_cls_vid.setdefault((gt.class_idx, gt.video_id), []).append((gt.start_frame, gt.end_frame))
        if gt.class_idx in gt_count_by_cls:
            gt_count_by_cls[gt.class_idx] += 1

    pred_by_cls: dict[int, list[Proposal]] = {c: [] for c in range(1, num_anomaly_classes + 1)}
    for p in predictions:
        if p.class_idx in pred_by_cls:
            pred_by_cls[p.class_idx].append(p)
    for c in pred_by_cls:
        pred_by_cls[c].sort(key=lambda x: x.score, reverse=True)

    map_by_iou: dict[str, float] = {}
    per_class_by_iou: dict[str, dict[int, float]] = {}

    for tiou in iou_thresholds:
        cls_aps: list[float] = []
        cls_map: dict[int, float] = {}
        for c in range(1, num_anomaly_classes + 1):
            npos = gt_count_by_cls[c]
            if npos == 0:
                continue
            preds = pred_by_cls[c]
            if not preds:
                cls_aps.append(0.0)
                cls_map[c] = 0.0
                continue

            matched: dict[str, np.ndarray] = {}
            tp = np.zeros(len(preds), dtype=np.float64)
            fp = np.zeros(len(preds), dtype=np.float64)

            for i, p in enumerate(preds):
                gts = gt_by_cls_vid.get((c, p.video_id), [])
                if not gts:
                    fp[i] = 1.0
                    continue
                if p.video_id not in matched:
                    matched[p.video_id] = np.zeros(len(gts), dtype=np.bool_)

                best_iou = -1.0
                best_j = -1
                for j, (gs, ge) in enumerate(gts):
                    iou = temporal_iou_1d(p.start_frame, p.end_frame, gs, ge)
                    if iou > best_iou:
                        best_iou = iou
                        best_j = j

                if best_iou >= tiou and best_j >= 0 and not matched[p.video_id][best_j]:
                    tp[i] = 1.0
                    matched[p.video_id][best_j] = True
                else:
                    fp[i] = 1.0

            tp_cum = np.cumsum(tp)
            fp_cum = np.cumsum(fp)
            rec = tp_cum / float(npos)
            prec = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)
            ap = _compute_ap_voc(rec, prec) * 100.0
            cls_aps.append(ap)
            cls_map[c] = ap

        key = f"{tiou:.1f}"
        map_by_iou[key] = float(np.mean(cls_aps)) if cls_aps else 0.0
        per_class_by_iou[key] = cls_map

    avg_map = float(np.mean(list(map_by_iou.values()))) if map_by_iou else 0.0
    return {
        "mAP@IoU": map_by_iou,
        "AVG": avg_map,
        "per_class_ap": per_class_by_iou,
        "num_predictions": len(predictions),
        "num_ground_truths": len(ground_truths),
    }
