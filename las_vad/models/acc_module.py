"""Anomaly-Connected Components Module (ACC, Paper Sec 3.3, Eqs. 12-13).

Implements:
- Pairwise visual cosine similarity A_v over valid tokens 0..T_i-1.
- Cross-modal rectification A_w[i,j] = A_v[i,j] * (1 + eta * max_c min(q^l[i,c], q^l[j,c])).
- Binary thresholding A = (A_w > tau) and iterative DFS connected components B_1..B_r.
- Optional K-Means(k=r) partitioning alternative (Paper Fig. 2 ablation).
- Ground-truth video-level label prior masking during training.
- Nearest component prototype pseudo-label assignment g in R^{B x T x (C+1)} (detached).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def dfs_connected_components(adj_bool: np.ndarray) -> list[list[int]]:
    """Iterative DFS connected components on an undirected boolean adjacency matrix (T, T)."""
    n = int(adj_bool.shape[0])
    visited = np.zeros(n, dtype=np.bool_)
    components: list[list[int]] = []
    for start in range(n):
        if visited[start]:
            continue
        stack = [start]
        visited[start] = True
        comp: list[int] = []
        while stack:
            u = stack.pop()
            comp.append(u)
            neighbors = np.flatnonzero(adj_bool[u])
            for v in neighbors:
                if not visited[v]:
                    visited[v] = True
                    stack.append(int(v))
        comp.sort()
        components.append(comp)
    return components


def kmeans_partition(feats_norm: torch.Tensor, k: int, n_iter: int = 10) -> list[list[int]]:
    """Deterministic cosine K-Means partitioning with k clusters (Paper Fig. 2 ablation)."""
    n = feats_norm.size(0)
    k = max(1, min(int(k), n))
    if k == 1:
        return [list(range(n))]
    if k == n:
        return [[i] for i in range(n)]

    # Deterministic strided initialization
    init_idx = torch.linspace(0, n - 1, k, device=feats_norm.device).long()
    centroids = F.normalize(feats_norm[init_idx].clone(), p=2, dim=-1, eps=1e-8)

    assign = torch.zeros(n, dtype=torch.long, device=feats_norm.device)
    for _ in range(n_iter):
        sim = torch.matmul(feats_norm, centroids.transpose(0, 1))  # (N, k)
        new_assign = sim.argmax(dim=1)
        if torch.equal(new_assign, assign):
            break
        assign = new_assign
        for c in range(k):
            mask = assign == c
            if mask.any():
                centroids[c] = F.normalize(feats_norm[mask].mean(dim=0), p=2, dim=-1, eps=1e-8)

    assign_np = assign.detach().cpu().numpy()
    components: list[list[int]] = []
    for c in range(k):
        members = np.flatnonzero(assign_np == c).tolist()
        if members:
            components.append(members)
    return components if components else [list(range(n))]


class ACCModule(nn.Module):
    def __init__(
        self,
        eta: float = 0.5,
        tau: float = 0.9,
        mode: str = "dfs",
        use_rectify: bool = True,
        use_label_prior: bool = True,
    ):
        super().__init__()
        if mode not in ("dfs", "kmeans"):
            raise ValueError(f"ACC mode must be 'dfs' or 'kmeans', got '{mode}'")
        self.eta = float(eta)
        self.tau = float(tau)
        self.mode = mode
        self.use_rectify = bool(use_rectify)
        self.use_label_prior = bool(use_label_prior)

    @torch.no_grad()
    def forward(
        self,
        x_f: torch.Tensor,
        q_l: torch.Tensor,
        p_f: torch.Tensor,
        valid_mask: torch.Tensor,
        label_vec: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[int]]:
        """
        Args:
            x_f: (B, T, D)
            q_l: (B, T, C+1) cross-modal probabilities
            p_f: (B, T, C+1) fused fine-grained probabilities
            valid_mask: (B, T) bool
            label_vec: optional (B, C+1) training video-level labels for prior masking
        Returns:
            pseudo_labels: (B, T, C+1) detached frame-level pseudo-labels g
            num_components: list of int r_i per video
        """
        bsz, max_t, num_classes = p_f.shape
        device = x_f.device
        pseudo_labels = torch.zeros((bsz, max_t, num_classes), dtype=p_f.dtype, device=device)
        num_components: list[int] = []

        x_det = x_f.detach()
        ql_det = q_l.detach()
        pf_det = p_f.detach()

        for b in range(bsz):
            t_len = int(valid_mask[b].sum().item())
            if t_len <= 0:
                num_components.append(0)
                continue

            xb = x_det[b, :t_len]  # (T_b, D)
            qlb = ql_det[b, :t_len]  # (T_b, C+1)
            pfb = pf_det[b, :t_len]  # (T_b, C+1)

            xb_norm = F.normalize(xb, p=2, dim=-1, eps=1e-8)
            a_v = torch.matmul(xb_norm, xb_norm.transpose(0, 1))  # (T_b, T_b)

            if self.use_rectify:
                # max_c min(q^l[i, c], q^l[j, c])
                rect = torch.minimum(qlb.unsqueeze(1), qlb.unsqueeze(0)).max(dim=-1).values
                a_w = a_v * (1.0 + self.eta * rect)
            else:
                a_w = a_v

            adj = a_w > self.tau
            adj = adj | adj.transpose(0, 1)
            adj.fill_diagonal_(True)

            dfs_comps = dfs_connected_components(adj.cpu().numpy())
            r = len(dfs_comps)
            num_components.append(r)

            if self.mode == "kmeans":
                components = kmeans_partition(xb_norm, k=r)
            else:
                components = dfs_comps

            # Build component feature prototypes X_ac^k and semantic prototypes y_proto^k
            feat_protos = []
            sem_protos = []
            for comp in components:
                idx = torch.tensor(comp, dtype=torch.long, device=device)
                f_proto = F.normalize(xb[idx].mean(dim=0), p=2, dim=-1, eps=1e-8)
                s_proto = pfb[idx].mean(dim=0)
                feat_protos.append(f_proto)
                sem_protos.append(s_proto)

            feat_proto_mat = torch.stack(feat_protos, dim=0)  # (R, D)
            sem_proto_mat = torch.stack(sem_protos, dim=0)  # (R, C+1)

            # Ground-truth video-level label prior masking during training (Fix #5)
            if self.use_label_prior and label_vec is not None:
                lv = label_vec[b]
                is_normal_video = float(lv[1:].sum().item()) < 0.5
                if is_normal_video:
                    sem_proto_mat.zero_()
                    sem_proto_mat[:, 0] = 1.0
                else:
                    allowed = torch.zeros(num_classes, dtype=torch.bool, device=device)
                    allowed[0] = True
                    allowed[1:] = lv[1:] > 0.5
                    sem_proto_mat = sem_proto_mat * allowed.to(sem_proto_mat.dtype).unsqueeze(0)
                    row_sum = sem_proto_mat.sum(dim=-1, keepdim=True)
                    fallback = allowed.to(sem_proto_mat.dtype) / allowed.sum().clamp(min=1).to(sem_proto_mat.dtype)
                    sem_proto_mat = torch.where(
                        row_sum > 1e-8,
                        sem_proto_mat / row_sum.clamp(min=1e-8),
                        fallback.unsqueeze(0).expand_as(sem_proto_mat),
                    )

            # Assign each valid frame the semantic prototype of its nearest component feature prototype
            frame_proto_sim = torch.matmul(xb_norm, feat_proto_mat.transpose(0, 1))  # (T_b, R)
            nearest = frame_proto_sim.argmax(dim=-1)  # (T_b,)
            pseudo_labels[b, :t_len] = sem_proto_mat[nearest]

        return pseudo_labels.detach(), num_components
