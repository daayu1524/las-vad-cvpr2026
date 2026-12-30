"""Training losses, coarse/fine-grained evaluation metrics, and GPU-safe trainer."""

from las_vad.engine.losses import LASVADLoss
from las_vad.engine.metrics import (
    Proposal,
    compute_coarse_metrics,
    compute_detection_map,
    expand_snippet_scores,
    generate_fine_proposals,
    temporal_nms_1d,
)
from las_vad.engine.trainer import configure_gpu_0, evaluate_model, seed_everything, train_and_evaluate

__all__ = [
    "LASVADLoss",
    "Proposal",
    "compute_coarse_metrics",
    "compute_detection_map",
    "configure_gpu_0",
    "evaluate_model",
    "expand_snippet_scores",
    "generate_fine_proposals",
    "seed_everything",
    "temporal_nms_1d",
    "train_and_evaluate",
]
