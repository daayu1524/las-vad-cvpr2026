"""LAS-VAD composite loss functions (Paper Sec 3.1 Eqs. 2-9 & Sec 3.2 Eq. 11).

All terms strictly respect valid_mask (t < T_i) so padded positions never contribute.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from las_vad.configs.presets import LASVADConfig


class LASVADLoss(nn.Module):
    def __init__(self, cfg: LASVADConfig):
        super().__init__()
        self.lambda_reg = float(cfg.lambda_reg)
        self.w_aux = float(cfg.w_aux)
        self.gamma_cst = float(cfg.gamma_cst)
        self.w_logit_mil = float(cfg.w_logit_mil)
        self.w_prob_neg = float(cfg.w_prob_neg)
        self.mil_k_divisor = max(1, int(cfg.mil_k_divisor))

    def forward(
        self,
        outputs: dict[str, torch.Tensor | list[int] | None],
        label_vec: torch.Tensor,
        lengths: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """
        Args:
            outputs: dict returned by LASVAD.forward(...)
            label_vec: (B, C+1) multi-hot or one-hot video-level labels (col 0 = normal)
            lengths: (B,) valid snippet lengths T_i
        """
        q_b1 = outputs["q_b1"]  # (B, T)
        q_m = outputs["q_m"]  # (B, T, C+1)
        p_f = outputs["p_f"]  # (B, T, C+1)
        logits_m = outputs.get("logits_m")
        logits_l = outputs.get("logits_l")
        logits_a = outputs.get("logits_a")
        valid_mask = outputs["valid_mask"]  # (B, T) bool
        acc_pseudo = outputs["acc_pseudo_labels"]  # (B, T, C+1) or None
        loss_cst = outputs["loss_cst"]  # scalar tensor

        assert isinstance(q_b1, torch.Tensor)
        assert isinstance(q_m, torch.Tensor)
        assert isinstance(p_f, torch.Tensor)
        assert isinstance(valid_mask, torch.Tensor)
        assert isinstance(loss_cst, torch.Tensor)

        bsz = q_b1.size(0)
        bin_y = (label_vec[:, 1:].sum(dim=1) > 0.5).to(q_b1.dtype)  # 1 if abnormal else 0

        # Per-video valid-length Top-K MIL pooling (Eqs. 2 & 4)
        p_b1_list = []
        p_v_list = []
        lm_list, ll_list, la_list = [], [], []
        use_logit_mil = self.w_logit_mil > 0.0 and isinstance(logits_m, torch.Tensor) and isinstance(logits_l, torch.Tensor)
        has_la = use_logit_mil and isinstance(logits_a, torch.Tensor)

        for i in range(bsz):
            t_i = max(1, min(int(lengths[i].item()), q_b1.size(1)))
            k_i = max(t_i // self.mil_k_divisor, 1)
            k_i = min(k_i, t_i)
            p_b1_list.append(torch.topk(q_b1[i, :t_i], k=k_i, dim=0).values.mean())
            p_v_list.append(torch.topk(p_f[i, :t_i, :], k=k_i, dim=0).values.mean(dim=0))
            if use_logit_mil:
                lm_list.append(torch.topk(logits_m[i, :t_i, :], k=k_i, dim=0).values.mean(dim=0))
                ll_list.append(torch.topk(logits_l[i, :t_i, :], k=k_i, dim=0).values.mean(dim=0))
                if has_la:
                    la_list.append(torch.topk(logits_a[i, :t_i, :], k=k_i, dim=0).values.mean(dim=0))

        p_b1 = torch.stack(p_b1_list, dim=0).clamp(1e-6, 1.0 - 1e-6)  # (B,)
        loss_ags = F.binary_cross_entropy(p_b1, bin_y)

        # Fine-grained MIL classification loss (Eq. 5) + VadCLIP logit-space Top-K MIL:
        # 1) Positive NLL on ground-truth classes (exact Eq. 5): -sum_c lv[c] * log(p_v[c]).
        # 2) Negative BCE on absent anomaly classes c >= 1 ONLY (calibrates p_f for theta_v/theta_s).
        # 3) Logit-space Top-K MIL CE on visual/text/intention branches (prevents probability saturation).
        p_v = torch.stack(p_v_list, dim=0).clamp(1e-6, 1.0 - 1e-6)  # (B, C+1)
        lv = label_vec / label_vec.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        loss_fg_pos = -torch.mean(torch.sum(lv * torch.log(p_v), dim=-1))

        absent_abn_mask = (label_vec[:, 1:] < 0.5).to(p_v.dtype)  # (B, C)
        absent_count = absent_abn_mask.sum(dim=-1).clamp(min=1.0)
        loss_fg_neg = -torch.mean(
            torch.sum(absent_abn_mask * torch.log((1.0 - p_v[:, 1:]).clamp(min=1e-6)), dim=-1) / absent_count
        )
        loss_fg = loss_fg_pos + self.w_prob_neg * loss_fg_neg

        if use_logit_mil:
            ce_m = -torch.mean(torch.sum(lv * F.log_softmax(torch.stack(lm_list, dim=0), dim=-1), dim=-1))
            ce_l = -torch.mean(torch.sum(lv * F.log_softmax(torch.stack(ll_list, dim=0), dim=-1), dim=-1))
            if has_la:
                ce_a = -torch.mean(torch.sum(lv * F.log_softmax(torch.stack(la_list, dim=0), dim=-1), dim=-1))
                loss_logit_mil = (ce_m + ce_l + ce_a) / 3.0
            else:
                loss_logit_mil = 0.5 * (ce_m + ce_l)
            loss_fg = loss_fg + self.w_logit_mil * loss_logit_mil

        # Auxiliary ACC pseudo-label L1 supervision (Eq. 6)
        if acc_pseudo is not None and isinstance(acc_pseudo, torch.Tensor):
            per_frame_l1 = torch.abs(acc_pseudo - q_m).sum(dim=-1)  # (B, T)
            vid_means = []
            for i in range(bsz):
                t_i = max(1, min(int(lengths[i].item()), q_m.size(1)))
                vid_means.append(per_frame_l1[i, :t_i].mean())
            loss_aux = torch.stack(vid_means).mean()
        else:
            loss_aux = q_b1.new_tensor(0.0)

        # Consistency regularization L_reg (Eq. 8): |(1 - p^f[t, 0]) - q^b_1[t]|
        reg_diff = torch.abs((1.0 - p_f[:, :, 0]) - q_b1)  # (B, T)
        reg_means = []
        for i in range(bsz):
            t_i = max(1, min(int(lengths[i].item()), q_b1.size(1)))
            reg_means.append(reg_diff[i, :t_i].mean())
        loss_reg = torch.stack(reg_means).mean()

        loss_total = (
            loss_ags
            + loss_fg
            + self.w_aux * loss_aux
            + self.lambda_reg * loss_reg
            + self.gamma_cst * loss_cst
        )

        return {
            "loss_total": loss_total,
            "loss_ags": loss_ags.detach(),
            "loss_fg": loss_fg.detach(),
            "loss_aux": loss_aux.detach(),
            "loss_reg": loss_reg.detach(),
            "loss_cst": loss_cst.detach(),
        }
