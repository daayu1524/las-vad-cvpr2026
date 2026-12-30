"""Intention Awareness Mechanism (IAM, Paper Sec 3.2, Eqs. 10-11).

Implements:
- Position / Velocity / Acceleration kinematic decomposition with exact valid-length masking.
- 2-layer MLP intention classifier outputting q_int.
- Momentum prototype bank Z (beta=0.1) updated via EMA strictly during training.
- Positive bounded prototype cosine confidence modulation -> q^a = Softmax(q_int * w_int).
- Hard-mining cross-intention contrastive InfoNCE loss L_cst >= 0.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class IAMModule(nn.Module):
    def __init__(
        self,
        num_classes: int,
        d_model: int = 512,
        beta: float = 0.1,
        alpha: float = 0.35,
        hard_neg_m: int = 5,
        nce_temp: float = 0.1,
        max_contrastive_frames: int = 512,
        init_prototypes: torch.Tensor | None = None,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.d_model = d_model
        self.beta = float(beta)
        self.alpha = float(alpha)
        self.hard_neg_m = int(hard_neg_m)
        self.nce_temp = max(1e-3, float(nce_temp))
        self.max_contrastive_frames = int(max_contrastive_frames)

        # Kinematic feature decomposition: D/3 rounded up -> 171 for D=512
        self.d_kin = (d_model + 2) // 3  # 171 when d_model=512
        self.fc_pos = nn.Linear(d_model, self.d_kin)
        self.conv_vel = nn.Conv1d(self.d_kin, self.d_kin, kernel_size=3, padding=1)
        self.conv_acc = nn.Conv1d(self.d_kin, self.d_kin, kernel_size=3, padding=1)
        self.proj_int = (
            nn.Identity()
            if (self.d_kin * 3 == d_model)
            else nn.Linear(self.d_kin * 3, d_model)
        )

        # Two-layer MLP: FC(512, 512) -> ReLU -> FC(512, C+1)
        self.mlp_int = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(inplace=True),
            nn.Linear(d_model, num_classes),
        )

        # Momentum prototype bank Z in R^{(C+1) x D}
        if init_prototypes is not None and init_prototypes.shape == (num_classes, d_model):
            proto = F.normalize(init_prototypes.detach().float(), p=2, dim=-1)
        else:
            proto = F.normalize(torch.randn(num_classes, d_model), p=2, dim=-1)
        self.register_buffer("prototypes", proto)
        self.register_buffer("proto_initialized", torch.zeros(num_classes, dtype=torch.bool))

    def _compute_kinematic_features(
        self, x_f: torch.Tensor, valid_mask: torch.Tensor
    ) -> torch.Tensor:
        """Compute X_p, X_v, X_a, and X_int with exact valid-length padding isolation."""
        mask_f = valid_mask.unsqueeze(-1).to(x_f.dtype)  # (B, T, 1)
        x_p = self.fc_pos(x_f) * mask_f  # (B, T, d_kin)

        # Velocity diff: |X_p[t] - X_p[t-1]| for t >= 1, 0 at t=0 and padded positions
        x_v_diff = torch.zeros_like(x_p)
        if x_p.size(1) > 1:
            x_v_diff[:, 1:, :] = torch.abs(x_p[:, 1:, :] - x_p[:, :-1, :])
        x_v_diff = x_v_diff * mask_f

        # Conv1d(k=3, pad=1) on zero-masked tensor is bit-identical to unpadded Conv1d(pad=1)
        v_gate = torch.sigmoid(self.conv_vel(x_v_diff.transpose(1, 2)).transpose(1, 2))
        x_v = (v_gate * x_v_diff) * mask_f

        # Acceleration diff: |X_v[t] - X_v[t-1]| for t >= 1, 0 at t=0 and padded positions
        x_a_diff = torch.zeros_like(x_v)
        if x_v.size(1) > 1:
            x_a_diff[:, 1:, :] = torch.abs(x_v[:, 1:, :] - x_v[:, :-1, :])
        x_a_diff = x_a_diff * mask_f

        a_gate = torch.sigmoid(self.conv_acc(x_a_diff.transpose(1, 2)).transpose(1, 2))
        x_a = (a_gate * x_a_diff) * mask_f

        x_cat = torch.cat([x_p, x_v, x_a], dim=-1)  # (B, T, 3*d_kin)
        x_int = self.proj_int(x_cat) * mask_f  # (B, T, D)
        return x_int

    @torch.no_grad()
    def _update_prototypes(
        self,
        x_int: torch.Tensor,
        q_a: torch.Tensor,
        valid_mask: torch.Tensor,
        label_vec: torch.Tensor | None,
    ) -> None:
        """EMA update of intention prototype bank Z strictly during training."""
        bsz, seq_len, _ = x_int.shape
        x_int_norm = F.normalize(x_int.detach(), p=2, dim=-1, eps=1e-8)

        for c in range(self.num_classes):
            if label_vec is not None:
                # Only use videos that can legitimately contain class c:
                # class 0 (normal) can appear in any video; anomaly c>=1 only in videos with label_vec[:, c] > 0
                if c == 0:
                    vid_ok = torch.ones(bsz, dtype=torch.bool, device=x_int.device)
                else:
                    vid_ok = label_vec[:, c] > 0.5
                sel = valid_mask & vid_ok.unsqueeze(1) & (q_a[:, :, c] > self.alpha)
                # Warm-start fallback before q_a crosses alpha
                if not sel.any() and not bool(self.proto_initialized[c].item()) and vid_ok.any():
                    # Take highest-scoring valid frame from eligible videos
                    cand_scores = q_a[:, :, c].masked_fill(~(valid_mask & vid_ok.unsqueeze(1)), -1.0)
                    best_t = cand_scores.argmax(dim=1)  # (B,)
                    b_idx = torch.nonzero(vid_ok, as_tuple=False).squeeze(-1)
                    feats = x_int_norm[b_idx, best_t[b_idx]]
                    if feats.numel() > 0:
                        center = F.normalize(feats.mean(dim=0), p=2, dim=-1, eps=1e-8)
                        self.prototypes[c].copy_(center)
                        self.proto_initialized[c] = True
                    continue
            else:
                sel = valid_mask & (q_a[:, :, c] > self.alpha)

            if sel.any():
                center = F.normalize(x_int_norm[sel].mean(dim=0), p=2, dim=-1, eps=1e-8)
                updated = (1.0 - self.beta) * self.prototypes[c] + self.beta * center
                self.prototypes[c].copy_(F.normalize(updated, p=2, dim=-1, eps=1e-8))
                self.proto_initialized[c] = True

    def compute_contrastive_loss(
        self,
        x_int: torch.Tensor,
        q_a: torch.Tensor,
        valid_mask: torch.Tensor,
        label_vec: torch.Tensor | None = None,
        ref_probs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Hard-mining cross-intention contrastive InfoNCE loss L_cst (Eq. 11).

        Guaranteed non-negative (>= 0) by including the positive pair in the denominator.
        """
        device = x_int.device
        bsz, seq_len, _ = x_int.shape
        probs = ref_probs.detach() if ref_probs is not None else q_a.detach()

        # Assign frame intention labels respecting training video-level labels
        if label_vec is not None:
            allowed = torch.zeros_like(label_vec, dtype=torch.bool)
            allowed[:, 0] = True  # normal frames exist in both normal and abnormal videos
            allowed[:, 1:] = label_vec[:, 1:] > 0.5
            masked_p = probs.masked_fill(~allowed.unsqueeze(1), -1.0)
            frame_cls = masked_p.argmax(dim=-1)  # (B, T)
            # For pure normal videos, enforce normal label 0 everywhere
            pure_normal = (label_vec[:, 1:].sum(dim=-1) < 0.5)
            frame_cls = torch.where(pure_normal.unsqueeze(1), torch.zeros_like(frame_cls), frame_cls)
        else:
            frame_cls = probs.argmax(dim=-1)

        # Gather valid frames; subsample deterministically/balanced if > max_contrastive_frames
        valid_idx = torch.nonzero(valid_mask, as_tuple=False)  # (N_valid, 2)
        n_valid = valid_idx.size(0)
        if n_valid < 2:
            return x_int.sum() * 0.0

        if n_valid > self.max_contrastive_frames:
            # Prefer abnormal frames + evenly strided normal frames so both intentions are well-represented
            v_b = valid_idx[:, 0]
            v_t = valid_idx[:, 1]
            v_cls = frame_cls[v_b, v_t]
            abn_pos = torch.nonzero(v_cls > 0, as_tuple=False).squeeze(-1)
            nor_pos = torch.nonzero(v_cls == 0, as_tuple=False).squeeze(-1)
            half = self.max_contrastive_frames // 2

            chosen_parts = []
            if abn_pos.numel() > 0:
                if abn_pos.numel() > half:
                    step = torch.linspace(0, abn_pos.numel() - 1, half, device=device).long()
                    chosen_parts.append(abn_pos[step])
                else:
                    chosen_parts.append(abn_pos)
            rem = self.max_contrastive_frames - sum(p.numel() for p in chosen_parts)
            if nor_pos.numel() > 0 and rem > 0:
                if nor_pos.numel() > rem:
                    step = torch.linspace(0, nor_pos.numel() - 1, rem, device=device).long()
                    chosen_parts.append(nor_pos[step])
                else:
                    chosen_parts.append(nor_pos)
            sel_idx = torch.cat(chosen_parts, dim=0)
            valid_idx = valid_idx[sel_idx]

        v_b = valid_idx[:, 0]
        v_t = valid_idx[:, 1]
        feats = F.normalize(x_int[v_b, v_t], p=2, dim=-1, eps=1e-8)  # (N, D)
        cls = frame_cls[v_b, v_t]  # (N,)
        n = feats.size(0)

        sim = torch.matmul(feats, feats.transpose(0, 1)) / self.nce_temp  # (N, N)
        same = cls.unsqueeze(1) == cls.unsqueeze(0)
        eye = torch.eye(n, dtype=torch.bool, device=device)
        pos_mask = same & (~eye)
        neg_mask = ~same

        has_pos = pos_mask.any(dim=1)
        has_neg = neg_mask.any(dim=1)
        valid_anchors = has_pos & has_neg
        if not valid_anchors.any():
            return x_int.sum() * 0.0

        # Hardest positive: lowest similarity among same-class peers
        pos_sim = sim.masked_fill(~pos_mask, float("inf")).min(dim=1).values  # (N,)

        # Hardest top-M negatives: highest similarity among different-class peers
        neg_sim_mat = sim.masked_fill(~neg_mask, float("-inf"))
        m = min(self.hard_neg_m, n - 1)
        top_neg, _ = torch.topk(neg_sim_mat, k=m, dim=1)  # (N, M)

        # Restrict to valid anchors (where at least 1 pos and 1 neg exist)
        pos_v = pos_sim[valid_anchors].unsqueeze(1)  # (Nv, 1)
        neg_v = top_neg[valid_anchors]  # (Nv, M)

        # Stable InfoNCE: -log(exp(pos) / (exp(pos) + sum_m exp(neg_m))) >= 0
        logits = torch.cat([pos_v, neg_v], dim=1)  # (Nv, 1+M)
        loss = F.log_softmax(logits, dim=1)[:, 0].neg().mean()
        return loss

    def forward(
        self,
        x_f: torch.Tensor,
        valid_mask: torch.Tensor,
        label_vec: torch.Tensor | None = None,
        ref_probs: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        Args:
            x_f: (B, T, D)
            valid_mask: (B, T) bool
            label_vec: optional (B, C+1) multi-hot / one-hot video labels (training only)
            ref_probs: optional (B, T, C+1) reference probabilities for contrastive label mining
        """
        mask_f = valid_mask.unsqueeze(-1).to(x_f.dtype)
        x_int = self._compute_kinematic_features(x_f, valid_mask)
        q_int = self.mlp_int(x_int) * mask_f  # (B, T, C+1)

        # Prototype cosine confidence modulation (positive bounded in [0, 1])
        pred_cls = q_int.argmax(dim=-1)  # (B, T)
        proto_sel = self.prototypes[pred_cls]  # (B, T, D)
        cos_sim = F.cosine_similarity(x_int, proto_sel, dim=-1, eps=1e-8)  # (B, T) in [-1, 1]
        w_int = (0.5 * (1.0 + cos_sim)).unsqueeze(-1)  # (B, T, 1) in [0, 1]

        q_a = torch.softmax(q_int * w_int, dim=-1) * mask_f

        if self.training:
            self._update_prototypes(x_int, q_a, valid_mask, label_vec)
            loss_cst = self.compute_contrastive_loss(
                x_int=x_int,
                q_a=q_a,
                valid_mask=valid_mask,
                label_vec=label_vec,
                ref_probs=ref_probs,
            )
        else:
            loss_cst = x_int.new_tensor(0.0)

        return {
            "x_int": x_int,
            "q_int": q_int,
            "w_int": w_int * mask_f,
            "q_a": q_a,
            "loss_cst": loss_cst,
        }
