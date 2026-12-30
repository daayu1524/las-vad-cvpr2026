"""Configuration dataclasses and dataset class schemas for LAS-VAD."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any

UCF_CLASS_NAMES: list[str] = [
    "normal",
    "abuse",
    "arrest",
    "arson",
    "assault",
    "burglary",
    "explosion",
    "fighting",
    "roadAccidents",
    "robbery",
    "shooting",
    "shoplifting",
    "stealing",
    "vandalism",
]

# Official UCF-Crime canonical folder / filename prefix -> class index
UCF_PREFIX_TO_IDX: dict[str, int] = {
    "Normal": 0,
    "Abuse": 1,
    "Arrest": 2,
    "Arson": 3,
    "Assault": 4,
    "Burglary": 5,
    "Explosion": 6,
    "Fighting": 7,
    "RoadAccidents": 8,
    "Robbery": 9,
    "Shooting": 10,
    "Shoplifting": 11,
    "Stealing": 12,
    "Vandalism": 13,
}

# Official XD-Violence class order matching LAS-VAD Figs. 3 & 4
XD_CLASS_NAMES: list[str] = [
    "normal",
    "fighting",
    "shooting",
    "riot",
    "abuse",
    "car accident",
    "explosion",
]

XD_CODE_TO_IDX: dict[str, int] = {
    "A": 0,
    "B1": 1,  # Fighting
    "B2": 2,  # Shooting
    "B4": 3,  # Riot
    "B5": 4,  # Abuse
    "B6": 5,  # Car accident
    "G": 6,   # Explosion
}

DEFAULT_ATTR_JSON = Path(__file__).resolve().parent / "anomaly_attributes.json"


def load_anomaly_attributes(
    dataset: str,
    style: str = "default_gpt4_style",
    json_path: str | Path | None = None,
) -> tuple[list[str], list[str]]:
    """Return ordered (category_prompts, attribute_descriptions) for dataset."""
    path = Path(json_path) if json_path is not None else DEFAULT_ATTR_JSON
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if style not in data:
        raise ValueError(f"Unknown attribute style '{style}'. Available: {list(data.keys())}")
    ds_key = dataset.lower()
    if ds_key not in data[style]:
        raise ValueError(f"Unknown dataset '{dataset}' in attribute JSON.")
    class_names = UCF_CLASS_NAMES if ds_key == "ucf" else XD_CLASS_NAMES
    attr_map = data[style][ds_key]
    cat_prompts = [name for name in class_names]
    attr_texts = [attr_map[name] for name in class_names]
    return cat_prompts, attr_texts


@dataclass
class LASVADConfig:
    """Complete configuration for LAS-VAD model, training, and evaluation."""

    dataset: str = "xd"  # "xd" or "ucf"
    backbone: str = "clip"  # "clip" or "i3d"
    d_in: int = 512
    d_model: int = 512
    num_classes: int = 7  # C + 1 (7 for XD-Violence, 14 for UCF-Crime)

    # Temporal backbone
    max_len: int = 256
    window_size: int = 8
    num_heads: int = 1
    num_layers: int = 1
    shift_windows: bool = False
    input_scale: float = 1.0
    layerscale_init: float = 0.1
    gcn_temp: float = 1.0
    gcn_sim_thresh: float = 0.7
    gcn_residual_init: float = 0.1
    use_distance_adj: bool = True
    dropout: float = 0.1
    l2_norm_input: bool = False

    # Cross-modal & LLM Anomaly Attribute Guidance (AAT)
    use_aat: bool = True
    attr_style: str = "default_gpt4_style"
    logit_scale_init: float = 14.2857  # 1 / 0.07 (CLIP / VadCLIP standard)
    aat_init_alpha: float = 0.25

    # Intention Awareness Mechanism (IAM, Sec 3.2)
    use_iam: bool = True
    iam_beta: float = 0.1
    iam_alpha: float = 0.35
    iam_hard_neg_m: int = 5
    iam_nce_temp: float = 0.1
    iam_max_contrastive_frames: int = 512

    # Anomaly-Connected Components (ACC, Sec 3.3)
    use_acc: bool = True
    acc_mode: str = "dfs"  # "dfs" or "kmeans"
    acc_eta: float = 0.5
    acc_tau: float = 0.9
    acc_use_rectify: bool = True
    acc_use_label_prior: bool = True

    # Loss weights (Sec 3.1 + 3.2)
    lambda_reg: float = 0.3
    w_aux: float = 1.0
    gamma_cst: float = 0.1
    w_logit_mil: float = 0.5
    w_prob_neg: float = 1.0
    mil_k_divisor: int = 16

    # Optimization (Sec 4.1)
    lr: float = 2e-5
    weight_decay: float = 1e-4
    batch_half: int = 32  # 32 normal + 32 abnormal = 64
    epochs: int = 10
    grad_clip: float = 5.0
    seed: int = 0
    milestones: list[int] = field(default_factory=lambda: [5, 8])
    lr_gamma: float = 0.5

    # Fine-grained inference & AutoLoc OIC + NMS (Sec 3.4)
    theta_v: float = 0.1
    theta_s: float = 0.2
    oic_alpha: float = 0.25
    oic_gamma_v: float = 1.0
    proposal_smooth_win: int = 5
    nms_iou: float = 0.5
    snippet_len: int = 16

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
