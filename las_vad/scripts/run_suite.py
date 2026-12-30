"""Multi-experiment suite orchestrator for Stage 2 (Baseline Parity) & Stage 3 (Full Benchmarks + Ablations)."""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
import json
import os
from pathlib import Path
import time
from typing import Any

import torch

from las_vad.configs.presets import LASVADConfig
from las_vad.data.datasets import DatasetBundle, load_ucf_dataset, load_xd_dataset
from las_vad.data.text_cache import extract_or_load_clip_text_embeddings
from las_vad.engine.trainer import configure_gpu_0, train_and_evaluate


def select_qualitative_xd_videos(bundle: DatasetBundle) -> list[str]:
    """Pick clean Fighting (B1) and Explosion (G) test videos for Fig. 3 style w/o IAM vs w/ IAM curves."""
    fighting_id = None
    explosion_id = None
    for item in bundle.test_items:
        if not item.gt_intervals:
            continue
        if fighting_id is None and item.label_vec[1] > 0.5 and item.label_vec[1:].sum() == 1.0:
            if 60 <= item.num_snippets <= 300:
                fighting_id = item.video_id
        if explosion_id is None and item.label_vec[6] > 0.5 and item.label_vec[1:].sum() == 1.0:
            if 60 <= item.num_snippets <= 300:
                explosion_id = item.video_id
        if fighting_id and explosion_id:
            break
    return [v for v in (fighting_id, explosion_id) if v is not None]


def run_stage2_baseline(args: argparse.Namespace, device: torch.device) -> list[dict[str, Any]]:
    """Stage 2: Bare baseline (w/o AAT, ACC, IAM) parity check on XD-CLIP and UCF-CLIP."""
    results = []

    # 1. XD-Violence CLIP bare baseline
    xd_bundle = load_xd_dataset(
        clip_root=args.xd_clip_root,
        i3d_root=args.xd_i3d_root,
        official_splits_dir=args.xd_splits_dir,
        backbone="clip",
        max_len=256,
    )
    x_lang_xd, x_aux_xd = extract_or_load_clip_text_embeddings(
        "xd", "default_gpt4_style", args.clip_ckpt, args.vadclip_src, args.text_cache_dir, device="cpu"
    )
    cfg_xd = LASVADConfig(
        dataset="xd",
        backbone="clip",
        d_in=512,
        num_classes=7,
        input_scale=10.0,
        use_aat=False,
        use_acc=False,
        use_iam=False,
        lr=args.lr_xd_clip,
        epochs=args.epochs,
        milestones=[4, 8],
        lr_gamma=0.3,
        seed=args.seed,
        l2_norm_input=False,
    )
    results.append(
        _run_or_load(
            cfg_xd, xd_bundle, x_lang_xd, x_aux_xd, args.out_dir / "stage2_calib", "xd_clip_base", device, save_ckpt=False
        )
    )
    del xd_bundle

    # 2. UCF-Crime CLIP bare baseline (10-crop CLIP ViT-B/16)
    ucf_bundle = load_ucf_dataset(
        ucf_bank_root=args.ucf_bank_root,
        official_splits_dir=args.ucf_splits_dir,
        backbone="clip",
        max_len=256,
        train_all_crops=True,
        ucf_clip_root=args.ucf_clip_root,
    )
    x_lang_ucf, x_aux_ucf = extract_or_load_clip_text_embeddings(
        "ucf", "default_gpt4_style", args.clip_ckpt, args.vadclip_src, args.text_cache_dir, device="cpu"
    )
    cfg_ucf = LASVADConfig(
        dataset="ucf",
        backbone="clip",
        d_in=512,
        num_classes=14,
        input_scale=1.0,
        use_aat=False,
        use_acc=False,
        use_iam=False,
        lr=args.lr_clip,
        epochs=args.epochs,
        milestones=[4, 8],
        lr_gamma=0.3,
        seed=args.seed,
        l2_norm_input=False,
    )
    results.append(
        _run_or_load(
            cfg_ucf, ucf_bundle, x_lang_ucf, x_aux_ucf, args.out_dir / "stage2_calib", "ucf_clip_base", device, save_ckpt=False
        )
    )
    del ucf_bundle
    return results


def run_stage3_full(args: argparse.Namespace, device: torch.device) -> list[dict[str, Any]]:
    """Stage 3: Full Main Benchmarks (Tables 1-4) + XD-CLIP Ablations (Table 5, Fig. 2, Table 6)."""
    results: list[dict[str, Any]] = []
    out_main = args.out_dir / "main"
    out_ab = args.out_dir / "ablations"

    # === Part A: XD-Violence CLIP (Main + Table 5 Ablations + Fig. 2 K-Means + Table 6 LLM) ===
    xd_clip = load_xd_dataset(
        clip_root=args.xd_clip_root,
        i3d_root=args.xd_i3d_root,
        official_splits_dir=args.xd_splits_dir,
        backbone="clip",
        max_len=256,
    )
    qual_ids = select_qualitative_xd_videos(xd_clip)
    print(f"Selected qualitative XD videos for Fig. 3 curves: {qual_ids}", flush=True)

    x_lang_gpt, x_aux_gpt = extract_or_load_clip_text_embeddings(
        "xd", "default_gpt4_style", args.clip_ckpt, args.vadclip_src, args.text_cache_dir, device="cpu"
    )
    x_lang_ds, x_aux_ds = extract_or_load_clip_text_embeddings(
        "xd", "alt_llm_deepseek_style", args.clip_ckpt, args.vadclip_src, args.text_cache_dir, device="cpu"
    )

    xd_base_cfg = LASVADConfig(
        dataset="xd",
        backbone="clip",
        d_in=512,
        num_classes=7,
        input_scale=10.0,
        lr=args.lr_xd_clip,
        epochs=args.epochs,
        milestones=[5, 8],
        lr_gamma=0.5,
        seed=args.seed,
        l2_norm_input=False,
    )

    xd_ablations = [
        ("xd_clip_ab_base", replace(xd_base_cfg, use_aat=False, use_acc=False, use_iam=False), x_lang_gpt, x_aux_gpt, out_ab, False, []),
        ("xd_clip_ab_aat", replace(xd_base_cfg, use_aat=True, use_acc=False, use_iam=False), x_lang_gpt, x_aux_gpt, out_ab, False, []),
        ("xd_clip_ab_acc", replace(xd_base_cfg, use_aat=False, use_acc=True, use_iam=False), x_lang_gpt, x_aux_gpt, out_ab, False, []),
        ("xd_clip_ab_iam", replace(xd_base_cfg, use_aat=False, use_acc=False, use_iam=True), x_lang_gpt, x_aux_gpt, out_ab, False, []),
        ("xd_clip_ab_aat_acc", replace(xd_base_cfg, use_aat=True, use_acc=True, use_iam=False), x_lang_gpt, x_aux_gpt, out_ab, False, qual_ids),
        ("xd_clip_ab_acc_iam", replace(xd_base_cfg, use_aat=False, use_acc=True, use_iam=True), x_lang_gpt, x_aux_gpt, out_ab, False, []),
        ("xd_clip_full", replace(xd_base_cfg, use_aat=True, use_acc=True, use_iam=True), x_lang_gpt, x_aux_gpt, out_main, True, qual_ids),
        ("xd_clip_ab_kmeans", replace(xd_base_cfg, use_aat=True, use_acc=True, use_iam=True, acc_mode="kmeans"), x_lang_gpt, x_aux_gpt, out_ab, False, []),
        ("xd_clip_ab_deepseek", replace(xd_base_cfg, use_aat=True, use_acc=True, use_iam=True, attr_style="alt_llm_deepseek_style"), x_lang_ds, x_aux_ds, out_ab, False, []),
    ]

    for rname, rcfg, xl, xa, odir, save_ck, qids in xd_ablations:
        results.append(_run_or_load(rcfg, xd_clip, xl, xa, odir, rname, device, save_ckpt=save_ck, qual_ids=qids))
    del xd_clip
    torch.cuda.empty_cache()

    # === Part B: XD-Violence I3D (Main Table 1) ===
    xd_i3d = load_xd_dataset(
        clip_root=args.xd_clip_root,
        i3d_root=args.xd_i3d_root,
        official_splits_dir=args.xd_splits_dir,
        backbone="i3d",
        max_len=256,
        i3d_train_all_crops=not args.i3d_mean_train,
    )
    cfg_xd_i3d = LASVADConfig(
        dataset="xd",
        backbone="i3d",
        d_in=1024,
        num_classes=7,
        input_scale=1.0,
        use_aat=True,
        use_acc=True,
        use_iam=True,
        lr=args.lr_i3d,
        epochs=args.epochs,
        milestones=[4, 8],
        lr_gamma=0.3,
        seed=args.seed,
        l2_norm_input=False,
    )
    results.append(
        _run_or_load(cfg_xd_i3d, xd_i3d, x_lang_gpt, x_aux_gpt, out_main, "xd_i3d_full", device, save_ckpt=True)
    )
    del xd_i3d
    torch.cuda.empty_cache()

    # === Part C: UCF-Crime CLIP (Main Tables 2 & 4, 10-crop CLIP ViT-B/16) ===
    ucf_clip = load_ucf_dataset(
        ucf_bank_root=args.ucf_bank_root,
        official_splits_dir=args.ucf_splits_dir,
        backbone="clip",
        max_len=256,
        train_all_crops=True,
        ucf_clip_root=args.ucf_clip_root,
    )
    x_lang_ucf, x_aux_ucf = extract_or_load_clip_text_embeddings(
        "ucf", "default_gpt4_style", args.clip_ckpt, args.vadclip_src, args.text_cache_dir, device="cpu"
    )
    cfg_ucf_clip = LASVADConfig(
        dataset="ucf",
        backbone="clip",
        d_in=512,
        num_classes=14,
        input_scale=1.0,
        use_aat=True,
        use_acc=True,
        use_iam=True,
        lr=args.lr_clip,
        epochs=args.epochs,
        milestones=[5, 8],
        lr_gamma=0.5,
        seed=args.seed,
        l2_norm_input=False,
    )
    results.append(
        _run_or_load(cfg_ucf_clip, ucf_clip, x_lang_ucf, x_aux_ucf, out_main, "ucf_clip_full", device, save_ckpt=True)
    )
    del ucf_clip
    torch.cuda.empty_cache()

    # === Part D: UCF-Crime I3D (Main Table 2) ===
    ucf_i3d = load_ucf_dataset(
        ucf_bank_root=args.ucf_bank_root,
        official_splits_dir=args.ucf_splits_dir,
        backbone="i3d",
        max_len=256,
        train_all_crops=not args.i3d_mean_train,
    )
    cfg_ucf_i3d = LASVADConfig(
        dataset="ucf",
        backbone="i3d",
        d_in=2048,
        num_classes=14,
        input_scale=1.0,
        use_aat=True,
        use_acc=True,
        use_iam=True,
        lr=args.lr_i3d,
        epochs=args.epochs,
        milestones=[4, 8],
        lr_gamma=0.3,
        seed=args.seed,
        l2_norm_input=False,
    )
    results.append(
        _run_or_load(cfg_ucf_i3d, ucf_i3d, x_lang_ucf, x_aux_ucf, out_main, "ucf_i3d_full", device, save_ckpt=True)
    )
    del ucf_i3d
    torch.cuda.empty_cache()

    return results


def _run_or_load(
    cfg: LASVADConfig,
    bundle: DatasetBundle,
    x_lang: torch.Tensor,
    x_aux: torch.Tensor,
    out_dir: Path,
    run_name: str,
    device: torch.device,
    save_ckpt: bool = False,
    qual_ids: list[str] | None = None,
) -> dict[str, Any]:
    summary_path = out_dir / f"{run_name}_summary.json"
    if summary_path.is_file():
        print(f"[SKIP] Loaded existing summary: {summary_path}", flush=True)
        return json.loads(summary_path.read_text(encoding="utf-8"))

    res = train_and_evaluate(
        cfg=cfg,
        bundle=bundle,
        x_lang=x_lang,
        x_aux=x_aux,
        out_dir=out_dir,
        run_name=run_name,
        device=device,
        save_checkpoint=save_ckpt,
        save_qualitative_ids=qual_ids,
    )
    torch.cuda.empty_cache()
    return res


def export_summary_tables(results: list[dict[str, Any]], out_dir: Path, tag: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in results:
        cfg = r["config"]
        c = r["best_metrics"]["coarse"]
        f = r["best_metrics"]["fine"]
        m = f["mAP@IoU"]
        rows.append(
            {
                "run_name": r["run_name"],
                "dataset": cfg["dataset"],
                "backbone": cfg["backbone"],
                "AAT": cfg["use_aat"],
                "ACC": cfg["use_acc"],
                "IAM": cfg["use_iam"],
                "acc_mode": cfg["acc_mode"],
                "attr_style": cfg["attr_style"],
                "best_epoch": r["best_epoch"],
                "coarse_AP": round(float(c["ap"]), 2),
                "coarse_AUC": round(float(c["roc_auc"]), 2),
                "mAP@0.1": round(float(m["0.1"]), 2),
                "mAP@0.2": round(float(m["0.2"]), 2),
                "mAP@0.3": round(float(m["0.3"]), 2),
                "mAP@0.4": round(float(m["0.4"]), 2),
                "mAP@0.5": round(float(m["0.5"]), 2),
                "mAP_AVG": round(float(f["AVG"]), 2),
                "peak_vram_gib": r["peak_vram_gib"],
                "elapsed_sec": r["elapsed_sec"],
            }
        )

    csv_path = out_dir / f"{tag}_summary_table.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    json_path = out_dir / f"{tag}_summary_table.json"
    json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"Saved aggregated table: {csv_path}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Run LAS-VAD reproduction suite on GPU 0.")
    p.add_argument("--stage", choices=["stage2", "stage3"], required=True)
    p.add_argument("--out-dir", type=Path, default=Path("las_vad/results"))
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
    p.add_argument("--lr-clip", type=float, default=5e-5)
    p.add_argument("--lr-xd-clip", type=float, default=1e-4)
    p.add_argument("--lr-i3d", type=float, default=1e-4)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--mem-frac", type=float, default=0.50)
    p.add_argument("--i3d-mean-train", action="store_true")
    args = p.parse_args()

    t0 = time.monotonic()
    env = configure_gpu_0(mem_frac=args.mem_frac, min_free_gib=5.0)
    device = torch.device(env["device"])
    print(f"Suite [{args.stage}] starting on {env}", flush=True)

    if args.stage == "stage2":
        results = run_stage2_baseline(args, device)
    else:
        results = run_stage3_full(args, device)

    export_summary_tables(results, args.out_dir, args.stage)
    print(f"Suite [{args.stage}] complete in {time.monotonic() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
