"""CVPR 2026 LAS-VAD: Weakly Supervised Video Anomaly Detection with
Anomaly-Connected Components and Intention Reasoning.
"""

from las_vad.configs.presets import LASVADConfig
from las_vad.models.las_vad import LASVAD

__all__ = ["LASVAD", "LASVADConfig"]
