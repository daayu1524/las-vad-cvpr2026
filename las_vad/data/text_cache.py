"""Frozen OpenAI CLIP ViT-B/16 text embedding extraction and disk caching."""

from __future__ import annotations

import os
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

from las_vad.configs.presets import load_anomaly_attributes


def extract_or_load_clip_text_embeddings(
    dataset: str,
    attr_style: str = "default_gpt4_style",
    clip_ckpt: str | Path = Path(os.environ.get("CLIP_VIT_B16_CKPT", "weights/ViT-B-16.pt")),
    vadclip_src: str | Path = Path(os.environ.get("VADCLIP_SRC", "third_party/VadCLIP/src")),
    cache_dir: str | Path | None = None,
    device: str | torch.device = "cpu",
    attr_json: str | Path | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract (or load cached) normalized CLIP ViT-B/16 embeddings (X_lang, X_aux).

    Returns:
        x_lang: (C+1, 512) float32 L2-normalized category prompt embeddings
        x_aux:  (C+1, 512) float32 L2-normalized LLM attribute description embeddings
    """
    ds_key = dataset.lower()
    cache_path: Path | None = None
    if cache_dir is not None:
        cdir = Path(cache_dir)
        cdir.mkdir(parents=True, exist_ok=True)
        cache_path = cdir / f"clip_vitb16_{ds_key}_{attr_style}.pt"
        if cache_path.is_file():
            payload = torch.load(cache_path, map_location="cpu", weights_only=True)
            return payload["x_lang"].float(), payload["x_aux"].float()

    cat_prompts, attr_texts = load_anomaly_attributes(ds_key, style=attr_style, json_path=attr_json)
    vadclip_src_str = str(Path(vadclip_src))
    if vadclip_src_str not in sys.path:
        sys.path.insert(0, vadclip_src_str)

    from clip import clip as vad_clip  # type: ignore[import-not-found]

    clip_model, _ = vad_clip.load(str(clip_ckpt), device=device)
    clip_model.eval()
    for p in clip_model.parameters():
        p.requires_grad = False

    def _encode(texts: list[str]) -> torch.Tensor:
        toks = vad_clip.tokenize(texts, truncate=True).to(device)
        with torch.no_grad():
            tok_emb = clip_model.encode_token(toks)
            emb = clip_model.encode_text(tok_emb, toks)
        return F.normalize(emb.float().cpu(), p=2, dim=-1, eps=1e-8)

    x_lang = _encode(cat_prompts)
    x_aux = _encode(attr_texts)

    if cache_path is not None:
        torch.save(
            {
                "dataset": ds_key,
                "attr_style": attr_style,
                "cat_prompts": cat_prompts,
                "attr_texts": attr_texts,
                "x_lang": x_lang,
                "x_aux": x_aux,
            },
            cache_path,
        )

    del clip_model
    return x_lang, x_aux
