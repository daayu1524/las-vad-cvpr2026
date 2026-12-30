"""Pre-extracted visual feature loaders (CLIP & I3D), valid-length masking, and GT parsers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Iterator

import numpy as np
import torch

from las_vad.configs.presets import UCF_PREFIX_TO_IDX, XD_CODE_TO_IDX


@dataclass
class GTInterval:
    video_id: str
    class_idx: int  # 1..C (anomaly class index, 0 is normal)
    start_frame: int
    end_frame: int


@dataclass
class TestVideoItem:
    __test__ = False
    video_id: str
    features: np.ndarray  # (Crops, T, D) float16 or float32
    num_snippets: int
    num_frames: int
    frame_gt: np.ndarray  # (num_frames,) int8 in {0, 1}
    label_vec: np.ndarray  # (C+1,) float32
    gt_intervals: list[GTInterval]


@dataclass
class DatasetBundle:
    name: str
    backbone: str
    num_classes: int  # C + 1
    d_in: int
    nor_x: np.ndarray  # (N_nor, L, D) float16/float32
    nor_l: np.ndarray  # (N_nor,) int64
    nor_y: np.ndarray  # (N_nor, C+1) float32
    abn_x: np.ndarray  # (N_abn, L, D) float16/float32
    abn_l: np.ndarray  # (N_abn,) int64
    abn_y: np.ndarray  # (N_abn, C+1) float32
    test_items: list[TestVideoItem]


def process_feat_with_mask(feat: np.ndarray, max_len: int = 256) -> tuple[np.ndarray, int]:
    """Uniformly pool to max_len if T > max_len, or zero-pad to max_len if T <= max_len.

    Returns:
        padded: (max_len, D) float32
        valid_len: int in [1, max_len]
    """
    t, d = feat.shape
    if t <= 0:
        raise ValueError("Feature sequence cannot be empty.")
    if t > max_len:
        r = np.linspace(0, t, max_len + 1, dtype=np.int32)
        out = np.empty((max_len, d), dtype=np.float32)
        for i in range(max_len):
            s, e = int(r[i]), int(r[i + 1])
            out[i] = feat[s] if s >= e else feat[s:e].mean(axis=0)
        return out, max_len
    out = np.zeros((max_len, d), dtype=np.float32)
    out[:t] = feat.astype(np.float32, copy=False)
    return out, int(t)


def split_feat_for_inference(
    feat: np.ndarray, max_len: int = 256
) -> tuple[np.ndarray, np.ndarray, int]:
    """Split arbitrary-length feature sequence (T, D) into non-overlapping chunks of size max_len
    for native-resolution test-time evaluation without truncation.
    """
    t, d = feat.shape
    if t <= max_len:
        out = np.zeros((1, max_len, d), dtype=np.float32)
        out[0, :t] = feat.astype(np.float32, copy=False)
        lens = np.asarray([t], dtype=np.int64)
        return out, lens, int(t)

    n_chunks = (t + max_len - 1) // max_len
    out = np.zeros((n_chunks, max_len, d), dtype=np.float32)
    lens = np.empty(n_chunks, dtype=np.int64)
    for i in range(n_chunks):
        sub = feat[i * max_len : (i + 1) * max_len]
        out[i, : len(sub)] = sub.astype(np.float32, copy=False)
        lens[i] = len(sub)
    return out, lens, int(t)


def parse_xd_label_vec(stem: str) -> np.ndarray:
    """Parse XD-Violence filename stem into 7-class multi-hot vector [normal, B1, B2, B4, B5, B6, G]."""
    vec = np.zeros(7, dtype=np.float32)
    if "_label_" not in stem:
        raise ValueError(f"Cannot find '_label_' in XD-Violence stem: {stem}")
    code_str = stem.split("_label_")[-1]
    parts = [p for p in code_str.split("-") if p and p != "0"]
    for p in parts:
        if p not in XD_CODE_TO_IDX:
            raise ValueError(f"Unknown XD-Violence label code '{p}' in '{stem}'")
        vec[XD_CODE_TO_IDX[p]] = 1.0
    if vec.sum() == 0:
        vec[0] = 1.0
    return vec


def parse_ucf_label_vec(video_id: str, is_abn: bool | None = None) -> np.ndarray:
    """Parse UCF-Crime video ID into 14-class one-hot vector."""
    vec = np.zeros(14, dtype=np.float32)
    if is_abn is False or video_id.startswith("Normal"):
        vec[0] = 1.0
        return vec
    prefix = re.sub(r"[0-9].*", "", video_id).rstrip("_")
    if prefix not in UCF_PREFIX_TO_IDX:
        raise ValueError(f"Unknown UCF-Crime prefix '{prefix}' for video_id '{video_id}'")
    vec[UCF_PREFIX_TO_IDX[prefix]] = 1.0
    return vec


def load_xd_annotations(ann_path: Path) -> dict[str, list[tuple[int, int]]]:
    """Parse XD-Violence official_splits/test_annotations.txt -> {video_stem: [(s, e), ...]}."""
    ann_map: dict[str, list[tuple[int, int]]] = {}
    for line in ann_path.read_text(encoding="utf-8").splitlines():
        toks = line.strip().split()
        if not toks:
            continue
        vid = toks[0][:-4] if toks[0].endswith(".mp4") else toks[0]
        nums = [int(x) for x in toks[1:]]
        intervals = [(nums[i], nums[i + 1]) for i in range(0, len(nums) - 1, 2) if nums[i + 1] > nums[i]]
        ann_map[vid] = intervals
    return ann_map


def load_ucf_annotations(ann_path: Path) -> dict[str, tuple[int, list[tuple[int, int]]]]:
    """Parse UCF-Crime Temporal_Anomaly_Annotation_for_Testing_Videos.txt.

    Returns: {video_stem: (class_idx, [(s, e), ...])}
    """
    ann_map: dict[str, tuple[int, list[tuple[int, int]]]] = {}
    for line in ann_path.read_text(encoding="utf-8").splitlines():
        toks = line.strip().split()
        if len(toks) < 6:
            continue
        vid = toks[0][:-4] if toks[0].endswith(".mp4") else toks[0]
        cls_name = toks[1]
        cls_idx = UCF_PREFIX_TO_IDX.get(cls_name, 0)
        s1, e1, s2, e2 = int(toks[2]), int(toks[3]), int(toks[4]), int(toks[5])
        ivs: list[tuple[int, int]] = []
        if s1 >= 0 and e1 > s1:
            ivs.append((s1, e1))
        if s2 >= 0 and e2 > s2:
            ivs.append((s2, e2))
        ann_map[vid] = (cls_idx, ivs)
    return ann_map


def load_xd_dataset(
    clip_root: str | Path,
    i3d_root: str | Path,
    official_splits_dir: str | Path,
    backbone: str = "clip",
    max_len: int = 256,
    i3d_train_all_crops: bool = True,
    snippet_len: int = 16,
) -> DatasetBundle:
    """Load XD-Violence CLIP (512-d) or I3D (1024-d, 5-crop) train/test dataset."""
    clip_root = Path(clip_root)
    i3d_root = Path(i3d_root)
    splits_dir = Path(official_splits_dir)
    ann_map = load_xd_annotations(splits_dir / "test_annotations.txt")

    nor_x, nor_l, nor_y = [], [], []
    abn_x, abn_l, abn_y = [], [], []
    test_items: list[TestVideoItem] = []

    if backbone == "clip":
        tr_dir = clip_root / "XD_Train_ten_crop_clip"
        te_dir = clip_root / "XD_Test_ten_crop_clip"
        train_files = sorted(tr_dir.glob("*.npy"))
        test_files = sorted(te_dir.glob("*.npy"))
        d_in = 512

        for fp in train_files:
            stem = fp.stem
            feat = np.load(fp).astype(np.float32)
            if feat.ndim != 2 or feat.shape[0] < 1:
                continue
            y = parse_xd_label_vec(stem)
            pf, pl = process_feat_with_mask(feat, max_len)
            if y[0] > 0.5:
                nor_x.append(pf.astype(np.float16))
                nor_l.append(pl)
                nor_y.append(y)
            else:
                abn_x.append(pf.astype(np.float16))
                abn_l.append(pl)
                abn_y.append(y)

        for fp in test_files:
            stem = fp.stem
            feat = np.load(fp).astype(np.float16)  # (T, 512)
            t_snip = int(feat.shape[0])
            n_frames = t_snip * snippet_len
            y = parse_xd_label_vec(stem)
            frame_gt = np.zeros(n_frames, dtype=np.int8)
            gt_ivs: list[GTInterval] = []
            if y[0] < 0.5:
                raw_ivs = ann_map.get(stem, [])
                abn_classes = [c for c in range(1, 7) if y[c] > 0.5]
                for s, e in raw_ivs:
                    s_c = max(0, min(s, n_frames))
                    e_c = max(s_c, min(e, n_frames))
                    if e_c > s_c:
                        frame_gt[s_c:e_c] = 1
                        for c_idx in abn_classes:
                            gt_ivs.append(GTInterval(stem, c_idx, s_c, e_c))
            test_items.append(
                TestVideoItem(
                    video_id=stem,
                    features=feat[None, :, :],  # (1, T, 512)
                    num_snippets=t_snip,
                    num_frames=n_frames,
                    frame_gt=frame_gt,
                    label_vec=y,
                    gt_intervals=gt_ivs,
                )
            )
    elif backbone == "i3d":
        tr_dir = i3d_root / "train" / "train_i3d"
        te_dir = i3d_root / "test" / "test"
        train_stems = sorted(p.name.rsplit("__", 1)[0] for p in tr_dir.glob("*__0.npy"))
        test_stems = sorted(p.name.rsplit("__", 1)[0] for p in te_dir.glob("*__0.npy"))
        d_in = 1024

        for stem in train_stems:
            y = parse_xd_label_vec(stem)
            crops = [np.load(tr_dir / f"{stem}__{c}.npy").astype(np.float32) for c in range(5)]
            views = crops if i3d_train_all_crops else [np.mean(crops, axis=0)]
            for feat in views:
                if feat.ndim != 2 or feat.shape[0] < 1:
                    continue
                pf, pl = process_feat_with_mask(feat, max_len)
                if y[0] > 0.5:
                    nor_x.append(pf.astype(np.float16))
                    nor_l.append(pl)
                    nor_y.append(y)
                else:
                    abn_x.append(pf.astype(np.float16))
                    abn_l.append(pl)
                    abn_y.append(y)

        for stem in test_stems:
            crops = np.stack(
                [np.load(te_dir / f"{stem}__{c}.npy").astype(np.float16) for c in range(5)],
                axis=0,
            )  # (5, T, 1024)
            t_snip = int(crops.shape[1])
            n_frames = t_snip * snippet_len
            y = parse_xd_label_vec(stem)
            frame_gt = np.zeros(n_frames, dtype=np.int8)
            gt_ivs = []
            if y[0] < 0.5:
                raw_ivs = ann_map.get(stem, [])
                abn_classes = [c for c in range(1, 7) if y[c] > 0.5]
                for s, e in raw_ivs:
                    s_c = max(0, min(s, n_frames))
                    e_c = max(s_c, min(e, n_frames))
                    if e_c > s_c:
                        frame_gt[s_c:e_c] = 1
                        for c_idx in abn_classes:
                            gt_ivs.append(GTInterval(stem, c_idx, s_c, e_c))
            test_items.append(
                TestVideoItem(
                    video_id=stem,
                    features=crops,  # (5, T, 1024)
                    num_snippets=t_snip,
                    num_frames=n_frames,
                    frame_gt=frame_gt,
                    label_vec=y,
                    gt_intervals=gt_ivs,
                )
            )
    else:
        raise ValueError(f"Unsupported XD-Violence backbone: {backbone}")

    return DatasetBundle(
        name="xd",
        backbone=backbone,
        num_classes=7,
        d_in=d_in,
        nor_x=np.stack(nor_x, axis=0),
        nor_l=np.asarray(nor_l, dtype=np.int64),
        nor_y=np.stack(nor_y, axis=0),
        abn_x=np.stack(abn_x, axis=0),
        abn_l=np.asarray(abn_l, dtype=np.int64),
        abn_y=np.stack(abn_y, axis=0),
        test_items=test_items,
    )


def load_ucf_dataset(
    ucf_bank_root: str | Path,
    official_splits_dir: str | Path,
    backbone: str = "clip",
    max_len: int = 256,
    train_all_crops: bool = True,
    single_crop_clip_root: str | Path | None = None,
    use_single_crop_clip: bool = False,
    ucf_clip_root: str | Path | None = None,
    snippet_len: int = 16,
) -> DatasetBundle:
    """Load UCF-Crime CLIP (512-d, 10-crop / precomputed bank / 1-crop) or I3D (2048-d)."""
    bank_root = Path(ucf_bank_root)
    splits_dir = Path(official_splits_dir)
    ann_map = load_ucf_annotations(splits_dir / "Temporal_Anomaly_Annotation_for_Testing_Videos.txt")

    nor_x, nor_l, nor_y = [], [], []
    abn_x, abn_l, abn_y = [], [], []
    test_items: list[TestVideoItem] = []

    if backbone == "clip" and ucf_clip_root is not None:
        clip_10crop_root = Path(ucf_clip_root)
        d_in = 512
        train_lines = [
            l.strip() for l in (splits_dir / "Anomaly_Train.txt").read_text(encoding="utf-8").splitlines() if l.strip()
        ]
        test_lines = [
            l.strip() for l in (splits_dir / "Anomaly_Test.txt").read_text(encoding="utf-8").splitlines() if l.strip()
        ]

        # Optional exact decoded frame counts from meta.npz so frame_gt matches official frame length
        bank_frame_lens: dict[str, int] = {}
        meta_path = bank_root / "cache" / "meta.npz"
        if meta_path.is_file():
            with np.load(meta_path, allow_pickle=False) as z:
                for vid_s, mlen in zip(z["video_ids"].tolist(), z["mask_lens"].tolist()):
                    bank_frame_lens[str(vid_s)] = int(mlen)

        for rel in train_lines:
            vid = Path(rel).stem
            is_abn = not ("Normal" in rel or vid.startswith("Normal"))
            y = parse_ucf_label_vec(vid, is_abn=is_abn)
            rel_base = rel[:-4] if rel.endswith(".mp4") else rel
            crop_arrays = [np.load(clip_10crop_root / f"{rel_base}__{c}.npy").astype(np.float32) for c in range(10)]
            views = crop_arrays if train_all_crops else [np.mean(crop_arrays, axis=0)]
            for feat in views:
                pf, pl = process_feat_with_mask(feat, max_len)
                if is_abn:
                    abn_x.append(pf.astype(np.float16))
                    abn_l.append(pl)
                    abn_y.append(y)
                else:
                    nor_x.append(pf.astype(np.float16))
                    nor_l.append(pl)
                    nor_y.append(y)

        for rel in test_lines:
            vid = Path(rel).stem
            is_abn = not ("Normal" in rel or vid.startswith("Normal"))
            rel_base = rel[:-4] if rel.endswith(".mp4") else rel
            crops = np.stack(
                [np.load(clip_10crop_root / f"{rel_base}__{c}.npy").astype(np.float16) for c in range(10)],
                axis=0,
            )  # (10, T, 512)
            t_snip = int(crops.shape[1])
            n_frames = bank_frame_lens.get(vid, t_snip * snippet_len)
            cls_idx, raw_ivs = ann_map.get(vid, (0, []))
            y = parse_ucf_label_vec(vid, is_abn=is_abn)
            frame_gt = np.zeros(n_frames, dtype=np.int8)
            gt_ivs: list[GTInterval] = []
            if is_abn:
                for s, e in raw_ivs:
                    s_c = max(0, min(s, n_frames))
                    e_c = max(s_c, min(e, n_frames))
                    if e_c > s_c:
                        frame_gt[s_c:e_c] = 1
                        gt_ivs.append(GTInterval(vid, cls_idx, s_c, e_c))
            test_items.append(
                TestVideoItem(
                    video_id=vid,
                    features=crops,
                    num_snippets=t_snip,
                    num_frames=n_frames,
                    frame_gt=frame_gt,
                    label_vec=y,
                    gt_intervals=gt_ivs,
                )
            )
    elif backbone == "clip" and use_single_crop_clip and single_crop_clip_root is not None:
        sc_root = Path(single_crop_clip_root)
        tr_dir = sc_root / "UCF_Train_ten_crop_clip"
        te_dir = sc_root / "UCF_Test_ten_crop_clip"
        d_in = 512

        for fp in sorted(tr_dir.glob("*.npy")):
            vid = fp.stem
            feat = np.load(fp).astype(np.float32)
            y = parse_ucf_label_vec(vid)
            pf, pl = process_feat_with_mask(feat, max_len)
            if y[0] > 0.5:
                nor_x.append(pf.astype(np.float16))
                nor_l.append(pl)
                nor_y.append(y)
            else:
                abn_x.append(pf.astype(np.float16))
                abn_l.append(pl)
                abn_y.append(y)

        for fp in sorted(te_dir.glob("*.npy")):
            vid = fp.stem
            feat = np.load(fp).astype(np.float16)
            t_snip = int(feat.shape[0])
            n_frames = t_snip * snippet_len
            cls_idx, raw_ivs = ann_map.get(vid, (0, []))
            y = parse_ucf_label_vec(vid, is_abn=(cls_idx > 0))
            frame_gt = np.zeros(n_frames, dtype=np.int8)
            gt_ivs: list[GTInterval] = []
            for s, e in raw_ivs:
                s_c = max(0, min(s, n_frames))
                e_c = max(s_c, min(e, n_frames))
                if e_c > s_c:
                    frame_gt[s_c:e_c] = 1
                    gt_ivs.append(GTInterval(vid, cls_idx, s_c, e_c))
            test_items.append(
                TestVideoItem(
                    video_id=vid,
                    features=feat[None, :, :],
                    num_snippets=t_snip,
                    num_frames=n_frames,
                    frame_gt=frame_gt,
                    label_vec=y,
                    gt_intervals=gt_ivs,
                )
            )
    else:
        if backbone not in ("clip", "i3d"):
            raise ValueError(f"Unsupported UCF-Crime backbone: {backbone}")
        d_in = 512 if backbone == "clip" else 2048
        meta_path = bank_root / "cache" / "meta.npz"
        banks_dir = bank_root / "banks"
        test_cache_path = bank_root / "cache" / f"{backbone}_test.npy"

        with np.load(meta_path, allow_pickle=False) as z:
            meta = {k: z[k].copy() for k in z.files}
        test_cache = np.load(test_cache_path, mmap_mode="r", allow_pickle=False)

        train_ids = [str(x) for x in meta["train_ids"].tolist()]
        train_is_abn = meta["train_is_abn"].astype(bool).tolist()
        for vid, is_abn in zip(train_ids, train_is_abn):
            y = parse_ucf_label_vec(vid, is_abn=is_abn)
            with np.load(banks_dir / f"{vid}.npz", allow_pickle=False) as bz:
                arr = bz[backbone]  # (10, T, D) float16
                views = [arr[c].astype(np.float32) for c in range(arr.shape[0])] if train_all_crops else [arr.astype(np.float32).mean(axis=0)]
            for feat in views:
                pf, pl = process_feat_with_mask(feat, max_len)
                if is_abn:
                    abn_x.append(pf.astype(np.float16))
                    abn_l.append(pl)
                    abn_y.append(y)
                else:
                    nor_x.append(pf.astype(np.float16))
                    nor_l.append(pl)
                    nor_y.append(y)

        cuts = np.r_[0, np.cumsum(meta["n_snippets"])]
        m_cuts = np.r_[0, np.cumsum(meta["mask_lens"])]
        test_ids = [str(x) for x in meta["video_ids"].tolist()]
        test_is_abn = meta["is_abn"].astype(bool).tolist()
        masks_concat = meta["masks_concat"]

        for idx, (vid, is_abn) in enumerate(zip(test_ids, test_is_abn)):
            a, b = int(cuts[idx]), int(cuts[idx + 1])
            ma, mb = int(m_cuts[idx]), int(m_cuts[idx + 1])
            # test_cache[a:b] has shape (T, 10, D) -> transpose to (10, T, D)
            crops = np.ascontiguousarray(test_cache[a:b].transpose(1, 0, 2))
            frame_gt = masks_concat[ma:mb].astype(np.int8).copy()
            n_frames = int(len(frame_gt))
            cls_idx, raw_ivs = ann_map.get(vid, (0, []))
            y = parse_ucf_label_vec(vid, is_abn=is_abn)
            gt_ivs = []
            if is_abn:
                for s, e in raw_ivs:
                    s_c = max(0, min(s, n_frames))
                    e_c = max(s_c, min(e, n_frames))
                    if e_c > s_c:
                        gt_ivs.append(GTInterval(vid, cls_idx, s_c, e_c))
            test_items.append(
                TestVideoItem(
                    video_id=vid,
                    features=crops,
                    num_snippets=int(crops.shape[1]),
                    num_frames=n_frames,
                    frame_gt=frame_gt,
                    label_vec=y,
                    gt_intervals=gt_ivs,
                )
            )

    return DatasetBundle(
        name="ucf",
        backbone=backbone,
        num_classes=14,
        d_in=d_in,
        nor_x=np.stack(nor_x, axis=0),
        nor_l=np.asarray(nor_l, dtype=np.int64),
        nor_y=np.stack(nor_y, axis=0),
        abn_x=np.stack(abn_x, axis=0),
        abn_l=np.asarray(abn_l, dtype=np.int64),
        abn_y=np.stack(abn_y, axis=0),
        test_items=test_items,
    )


class BalancedBatchIterator:
    """Deterministic balanced sampler yielding (batch_half Normal + batch_half Abnormal) per step."""

    def __init__(
        self,
        nor_x: np.ndarray,
        nor_l: np.ndarray,
        nor_y: np.ndarray,
        abn_x: np.ndarray,
        abn_l: np.ndarray,
        abn_y: np.ndarray,
        batch_half: int = 32,
        seed: int = 0,
    ):
        self.nor_x = nor_x
        self.nor_l = nor_l
        self.nor_y = nor_y
        self.abn_x = abn_x
        self.abn_l = abn_l
        self.abn_y = abn_y
        self.batch_half = int(batch_half)
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return max(1, min(len(self.nor_x), len(self.abn_x)) // self.batch_half)

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        n_nor = len(self.nor_x)
        n_abn = len(self.abn_x)
        bs = min(self.batch_half, n_nor, n_abn)
        n_steps = max(1, min(n_nor, n_abn) // bs)
        n_perm = self.rng.permutation(n_nor)
        a_perm = self.rng.permutation(n_abn)
        for st in range(n_steps):
            ni = n_perm[st * bs : (st + 1) * bs]
            ai = a_perm[st * bs : (st + 1) * bs]
            x = np.concatenate([self.nor_x[ni], self.abn_x[ai]], axis=0).astype(np.float32)
            l = np.concatenate([self.nor_l[ni], self.abn_l[ai]], axis=0).astype(np.int64)
            y = np.concatenate([self.nor_y[ni], self.abn_y[ai]], axis=0).astype(np.float32)
            yield torch.from_numpy(x), torch.from_numpy(l), torch.from_numpy(y)
