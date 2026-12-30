"""Full LAS-VAD model assembling TemporalBackbone, CrossModalAttrModule, IAM, and ACC."""

from __future__ import annotations

import torch
import torch.nn as nn

from las_vad.configs.presets import LASVADConfig
from las_vad.models.acc_module import ACCModule
from las_vad.models.cross_modal_attr import CrossModalAttrModule
from las_vad.models.iam_module import IAMModule
from las_vad.models.temporal_backbone import TemporalBackbone


class LASVAD(nn.Module):
    """CVPR 2026 LAS-VAD: Weakly Supervised Video Anomaly Detection with
    Anomaly-Connected Components and Intention Reasoning.
    """

    def __init__(
        self,
        cfg: LASVADConfig,
        x_lang: torch.Tensor | None = None,
        x_aux: torch.Tensor | None = None,
    ):
        super().__init__()
        self.cfg = cfg

        self.backbone = TemporalBackbone(
            d_in=cfg.d_in,
            d_model=cfg.d_model,
            max_len=cfg.max_len,
            window_size=cfg.window_size,
            num_heads=cfg.num_heads,
            num_layers=cfg.num_layers,
            shift_windows=cfg.shift_windows,
            input_scale=cfg.input_scale,
            layerscale_init=cfg.layerscale_init,
            gcn_temp=cfg.gcn_temp,
            gcn_sim_thresh=cfg.gcn_sim_thresh,
            gcn_residual_init=cfg.gcn_residual_init,
            use_distance_adj=cfg.use_distance_adj,
            dropout=cfg.dropout,
            l2_norm_input=cfg.l2_norm_input,
        )

        self.cross_modal = CrossModalAttrModule(
            num_classes=cfg.num_classes,
            d_model=cfg.d_model,
            use_aat=cfg.use_aat,
            logit_scale_init=cfg.logit_scale_init,
            aat_init_alpha=cfg.aat_init_alpha,
            x_lang=x_lang,
            x_aux=x_aux,
        )

        # Category-agnostic binary head (q^b_1 in (0, 1)) preserving feature magnitude signal
        self.coarse_head = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.d_model, 1),
        )
        # Category-aware visual head (q^m in simplex^{C+1}) preserving feature magnitude signal
        self.fine_head = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.d_model, cfg.num_classes),
        )

        if cfg.use_iam:
            self.iam: IAMModule | None = IAMModule(
                num_classes=cfg.num_classes,
                d_model=cfg.d_model,
                beta=cfg.iam_beta,
                alpha=cfg.iam_alpha,
                hard_neg_m=cfg.iam_hard_neg_m,
                nce_temp=cfg.iam_nce_temp,
                max_contrastive_frames=cfg.iam_max_contrastive_frames,
                init_prototypes=x_lang,
            )
        else:
            self.iam = None

        if cfg.use_acc:
            self.acc: ACCModule | None = ACCModule(
                eta=cfg.acc_eta,
                tau=cfg.acc_tau,
                mode=cfg.acc_mode,
                use_rectify=cfg.acc_use_rectify,
                use_label_prior=cfg.acc_use_label_prior,
            )
        else:
            self.acc = None

    @staticmethod
    def build_valid_mask(
        lengths: torch.Tensor | None, batch_size: int, seq_len: int, device: torch.device
    ) -> torch.Tensor:
        if lengths is None:
            return torch.ones((batch_size, seq_len), dtype=torch.bool, device=device)
        t_idx = torch.arange(seq_len, device=device).unsqueeze(0)  # (1, T)
        lens = lengths.to(device=device, dtype=torch.long).clamp(min=1, max=seq_len).unsqueeze(1)
        return t_idx < lens

    def forward(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor | None = None,
        label_vec: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | list[int] | None]:
        """
        Args:
            x: (B, T, D_in) visual snippet features
            lengths: optional (B,) valid snippet counts T_i <= T
            label_vec: optional (B, C+1) training video-level labels (multi-hot or one-hot)
        """
        bsz, seq_len, _ = x.shape
        valid_mask = self.build_valid_mask(lengths, bsz, seq_len, x.device)
        mask_f = valid_mask.unsqueeze(-1).to(x.dtype)

        x_h, x_f = self.backbone(x, valid_mask)
        q_l, logits_l, x_text = self.cross_modal(x_f, valid_mask)

        # Coarse binary anomaly score q^b_1 in (0, 1)^{B x T}
        coarse_logits = self.coarse_head(x_f).squeeze(-1)
        q_b1 = torch.sigmoid(coarse_logits) * valid_mask.to(x_f.dtype)

        # Fine-grained visual classifier q^m in (0, 1)^{B x T x (C+1)}
        fine_logits = self.fine_head(x_f) * mask_f
        q_m = torch.softmax(fine_logits, dim=-1) * mask_f

        # Intention Awareness Mechanism (IAM)
        if self.iam is not None:
            ref_probs = 0.5 * (q_m + q_l)
            iam_out = self.iam(x_f, valid_mask, label_vec=label_vec, ref_probs=ref_probs)
            q_a = iam_out["q_a"]
            q_int_mod = (iam_out["q_int"] * iam_out["w_int"]) * mask_f
            x_int = iam_out["x_int"]
            loss_cst = iam_out["loss_cst"]
            p_f = (q_m + q_a + q_l) / 3.0
        else:
            q_a = None
            q_int_mod = None
            x_int = None
            loss_cst = x_f.new_tensor(0.0)
            p_f = 0.5 * (q_m + q_l)

        p_f = p_f * mask_f

        # Anomaly-Connected Components (ACC)
        if self.acc is not None and self.training:
            acc_pseudo, num_comps = self.acc(
                x_f=x_f,
                q_l=q_l,
                p_f=p_f,
                valid_mask=valid_mask,
                label_vec=label_vec,
            )
        else:
            acc_pseudo = None
            num_comps = []

        # Coarse-grained inference fusion: 0.5 * ((1 - p^f[t, 0]) + q^b_1[t])
        coarse_fused = 0.5 * ((1.0 - p_f[:, :, 0]) + q_b1) * valid_mask.to(x_f.dtype)

        return {
            "x_h": x_h,
            "x_f": x_f,
            "x_int": x_int,
            "x_text": x_text,
            "valid_mask": valid_mask,
            "q_b1": q_b1,
            "q_m": q_m,
            "q_l": q_l,
            "q_a": q_a,
            "logits_m": fine_logits,
            "logits_l": logits_l,
            "logits_a": q_int_mod,
            "p_f": p_f,
            "coarse_fused": coarse_fused,
            "loss_cst": loss_cst,
            "acc_pseudo_labels": acc_pseudo,
            "acc_num_components": num_comps,
        }
