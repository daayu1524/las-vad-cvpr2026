"""Single-run CLI for CVPR 2026 LAS-VAD training and evaluation."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch

from las_vad.configs.presets import LASVADConfig
from las_vad.data.datasets import load_ucf_dataset, load_xd_dataset
from las_vad.data.text_cache import extract_or_load_clip_text_embeddings
from las_vad.engine.trainer import configure_gpu_0, train_and_evaluate


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train and evaluate CVPR 2026 LAS-VAD.")
    p.add_argument("--dataset", choices=["xd", "ucf"], required=True)
    p.add_argument("--backbone", choices=["clip", "i3d"], default="clip")
    p.add_argument("--run-name", type=str, required=True)
    p.add_argument("--out-dir", type=Path, required=True)

    # Dataset & feature paths (override via CLI flags or environment variables)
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
    p.add_argument("--use-single-crop-ucf-clip", action="store_true")
    p.add_argument("--use-bank-ucf-clip", action="store_true")
    p.add_argument("--no-multicrop-train", action="store_true")
    p.add_argument("--input-scale", type=float, default=None)

    # CLIP text cache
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

    # Ablation & hyperparameter flags
    p.add_argument("--no-aat", action="store_true")
    p.add_argument("--no-acc", action="store_true")
    p.add_argument("--no-iam", action="store_true")
    p.add_argument("--acc-mode", choices=["dfs", "kmeans"], default="dfs")
    p.add_argument("--no-acc-rectify", action="store_true")
    p.add_argument("--attr-style", choices=["default_gpt4_style", "alt_llm_deepseek_style"], default="default_gpt4_style")

    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--batch-half", type=int, default=32)
    p.add_argument("--lambda-reg", type=float, default=0.3)
    p.add_argument("--w-aux", type=float, default=1.0)
    p.add_argument("--gamma-cst", type=float, default=0.1)
    p.add_argument("--acc-eta", type=float, default=0.5)
    p.add_argument("--acc-tau", type=float, default=0.9)
    p.add_argument("--iam-beta", type=float, default=0.1)
    p.add_argument("--theta-v", type=float, default=0.1)
    p.add_argument("--theta-s", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--mem-frac", type=float, default=0.50)
    p.add_argument("--no-save-ckpt", action="store_true")
    p.add_argument("--qualitative-ids", nargs="*", default=[])
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    env = configure_gpu_0(mem_frac=args.mem_frac, min_free_gib=5.0)
    device = torch.device(env["device"])
    print(f"Environment: {env}", flush=True)

    if args.dataset == "xd":
        bundle = load_xd_dataset(
            clip_root=args.xd_clip_root,
            i3d_root=args.xd_i3d_root,
            official_splits_dir=args.xd_splits_dir,
            backbone=args.backbone,
            max_len=256,
            i3d_train_all_crops=not args.no_multicrop_train,
        )
    else:
        clip_10crop_root = (
            None
            if (args.use_single_crop_ucf_clip or args.use_bank_ucf_clip or args.backbone != "clip")
            else args.ucf_clip_root
        )
        bundle = load_ucf_dataset(
            ucf_bank_root=args.ucf_bank_root,
            official_splits_dir=args.ucf_splits_dir,
            backbone=args.backbone,
            max_len=256,
            train_all_crops=not args.no_multicrop_train,
            single_crop_clip_root=args.xd_clip_root,
            use_single_crop_clip=args.use_single_crop_ucf_clip,
            ucf_clip_root=clip_10crop_root,
        )

    print(
        f"Loaded {bundle.name}/{bundle.backbone}: nor={bundle.nor_x.shape}, "
        f"abn={bundle.abn_x.shape}, test_videos={len(bundle.test_items)}",
        flush=True,
    )

    x_lang, x_aux = extract_or_load_clip_text_embeddings(
        dataset=args.dataset,
        attr_style=args.attr_style,
        clip_ckpt=args.clip_ckpt,
        vadclip_src=args.vadclip_src,
        cache_dir=args.text_cache_dir,
        device="cpu",
    )

    in_scale = args.input_scale if args.input_scale is not None else (10.0 if (args.dataset == "xd" and args.backbone == "clip") else 1.0)
    cfg = LASVADConfig(
        dataset=args.dataset,
        backbone=args.backbone,
        d_in=bundle.d_in,
        d_model=512,
        num_classes=bundle.num_classes,
        input_scale=in_scale,
        use_aat=not args.no_aat,
        use_acc=not args.no_acc,
        use_iam=not args.no_iam,
        acc_mode=args.acc_mode,
        acc_use_rectify=not args.no_acc_rectify,
        attr_style=args.attr_style,
        epochs=args.epochs,
        lr=args.lr,
        batch_half=args.batch_half,
        lambda_reg=args.lambda_reg,
        w_aux=args.w_aux,
        gamma_cst=args.gamma_cst,
        acc_eta=args.acc_eta,
        acc_tau=args.acc_tau,
        iam_beta=args.iam_beta,
        theta_v=args.theta_v,
        theta_s=args.theta_s,
        seed=args.seed,
    )

    summary = train_and_evaluate(
        cfg=cfg,
        bundle=bundle,
        x_lang=x_lang,
        x_aux=x_aux,
        out_dir=args.out_dir,
        run_name=args.run_name,
        device=device,
        save_checkpoint=not args.no_save_ckpt,
        save_qualitative_ids=args.qualitative_ids,
    )
    bm = summary["best_metrics"]
    print(
        f"DONE {args.run_name}: AP={bm['coarse']['ap']:.2f} AUC={bm['coarse']['roc_auc']:.2f} "
        f"mAP_AVG={bm['fine']['AVG']:.2f} peak_vram={summary['peak_vram_gib']:.2f}GiB",
        flush=True,
    )


if __name__ == "__main__":
    main()
