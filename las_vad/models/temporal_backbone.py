"""Visual Temporal Backbone: Input Adapter, Local Window Transformer, and Global Similarity GCN.

Guarantees exact valid-length padding isolation: padded positions (t >= T_i) never
contribute to attention weights, GCN adjacency softmax, distance adjacency, or outputs.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class QuickGELU(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(1.702 * x)


class MaskedLocalAttentionBlock(nn.Module):
    """Pre-LN constrained local window multi-head self-attention block with LayerScale and exact padding mask."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        window_size: int = 8,
        shift_size: int = 0,
        dropout: float = 0.1,
        layerscale_init: float = 0.1,
    ):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.window_size = max(1, int(window_size))
        self.shift_size = int(shift_size)

        self.ln_1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.ls_1 = nn.Parameter(torch.full((d_model,), float(layerscale_init), dtype=torch.float32))

        self.ln_2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            QuickGELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )
        self.ls_2 = nn.Parameter(torch.full((d_model,), float(layerscale_init), dtype=torch.float32))

    def _window_allow_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        idx = torch.arange(seq_len, device=device)
        win_id = (idx + self.shift_size) // self.window_size
        return win_id.unsqueeze(1) == win_id.unsqueeze(0)  # (T, T) bool

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, T, D)
            valid_mask: (B, T) bool, True for valid frames t < T_i.
        """
        bsz, seq_len, dim = x.shape
        h = self.ln_1(x)
        qkv = self.qkv(h).reshape(bsz, seq_len, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)  # each (B, T, H, Dh)
        q = q.transpose(1, 2)  # (B, H, T, Dh)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)  # (B, H, T, T)

        win_allow = self._window_allow_mask(seq_len, x.device).unsqueeze(0)  # (1, T, T)
        key_valid = valid_mask.unsqueeze(1)  # (B, 1, T)
        allow = win_allow & key_valid  # (B, T, T)
        # Keep self-attention valid for padded query rows so softmax never sees all -inf
        eye = torch.eye(seq_len, dtype=torch.bool, device=x.device).unsqueeze(0)
        allow = allow | (~valid_mask.unsqueeze(2) & eye)

        scores = scores.masked_fill(~allow.unsqueeze(1), float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        attn = self.attn_drop(attn)

        out = torch.matmul(attn, v).transpose(1, 2).reshape(bsz, seq_len, dim)
        out = self.out_proj(out)

        mask_f = valid_mask.unsqueeze(-1).to(x.dtype)
        x = (x + self.ls_1 * out) * mask_f
        x = (x + self.ls_2 * self.mlp(self.ln_2(x))) * mask_f
        return x


class MaskedDistanceAdj(nn.Module):
    """VadCLIP-style learnable temporal distance adjacency with exact valid-length masking."""

    def __init__(self, sigma: float = 1.0, bias: float = 0.0):
        super().__init__()
        self.w = nn.Parameter(torch.tensor(sigma, dtype=torch.float32))
        self.b = nn.Parameter(torch.tensor(bias, dtype=torch.float32))

    def forward(self, valid_mask: torch.Tensor) -> torch.Tensor:
        bsz, seq_len = valid_mask.shape
        idx = torch.arange(seq_len, device=valid_mask.device, dtype=torch.float32)
        dist = torch.abs(idx.unsqueeze(0) - idx.unsqueeze(1))  # (T, T)
        raw = torch.exp(-torch.abs(dist / (torch.exp(self.w) + 1e-6)) + self.b)  # (T, T)
        raw = raw.unsqueeze(0).expand(bsz, -1, -1)
        key_mask = valid_mask.unsqueeze(1).to(raw.dtype)
        query_mask = valid_mask.unsqueeze(2).to(raw.dtype)
        masked = raw * key_mask * query_mask
        denom = masked.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        return masked / denom


class GlobalSimilarityGCN(nn.Module):
    """Sparse-thresholded Global similarity GCN (Eq. 1 + VadCLIP dual-branch stability)."""

    def __init__(
        self,
        d_model: int,
        gcn_temp: float = 1.0,
        sim_thresh: float = 0.7,
        residual_init: float = 0.1,
        use_distance_adj: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.gcn_temp = max(1e-3, float(gcn_temp))
        self.sim_thresh = float(sim_thresh)
        self.use_distance_adj = use_distance_adj

        if use_distance_adj:
            half = d_model // 2
            self.w_sim1 = nn.Linear(d_model, half, bias=False)
            self.w_sim2 = nn.Linear(half, half, bias=False)
            self.w_dist1 = nn.Linear(d_model, d_model - half, bias=False)
            self.w_dist2 = nn.Linear(d_model - half, d_model - half, bias=False)
            self.dis_adj = MaskedDistanceAdj()
            self.out_proj = nn.Linear(d_model, d_model)
            for m in (self.w_sim1, self.w_sim2, self.w_dist1, self.w_dist2, self.out_proj):
                nn.init.xavier_uniform_(m.weight, gain=0.5)
            nn.init.zeros_(self.out_proj.bias)
        else:
            self.w_sim1 = nn.Linear(d_model, d_model, bias=False)
            self.w_sim2 = None
            self.w_dist1 = None
            self.w_dist2 = None
            self.dis_adj = None
            self.out_proj = None
            nn.init.xavier_uniform_(self.w_sim1.weight, gain=0.5)

        self.res_scale = nn.Parameter(torch.full((d_model,), float(residual_init), dtype=torch.float32))
        self.act = nn.GELU()

    def forward(self, x_h: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x_h: (B, T, D)
            valid_mask: (B, T) bool
        Returns:
            x_f: (B, T, D) with padded positions strictly zeroed.
        """
        bsz, seq_len, _ = x_h.shape
        x_norm = F.normalize(x_h, p=2, dim=-1, eps=1e-8)
        sim = torch.bmm(x_norm, x_norm.transpose(1, 2))
        if self.sim_thresh > 0.0:
            sim = F.threshold(sim, self.sim_thresh, 0.0)
        sim = sim / self.gcn_temp

        key_valid = valid_mask.unsqueeze(1)  # (B, 1, T)
        eye = torch.eye(seq_len, dtype=torch.bool, device=x_h.device).unsqueeze(0)
        allow = key_valid | (~valid_mask.unsqueeze(2) & eye)
        sim = sim.masked_fill(~allow, float("-inf"))
        adj_sim = torch.softmax(sim, dim=-1)
        adj_sim = adj_sim * valid_mask.unsqueeze(2).to(x_h.dtype)

        if (
            self.use_distance_adj
            and self.w_sim2 is not None
            and self.w_dist1 is not None
            and self.w_dist2 is not None
            and self.dis_adj is not None
            and self.out_proj is not None
        ):
            adj_dist = self.dis_adj(valid_mask)
            h_sim = self.act(torch.bmm(adj_sim, self.w_sim2(self.act(torch.bmm(adj_sim, self.w_sim1(x_h))))))
            h_dist = self.act(torch.bmm(adj_dist, self.w_dist2(self.act(torch.bmm(adj_dist, self.w_dist1(x_h))))))
            delta = self.out_proj(torch.cat([h_sim, h_dist], dim=-1))
        else:
            delta = self.act(torch.bmm(adj_sim, self.w_sim1(x_h)))

        x_f = x_h + self.res_scale * delta
        return x_f * valid_mask.unsqueeze(-1).to(x_f.dtype)


class TemporalBackbone(nn.Module):
    """Input adapter + Local Window Transformer + Global Similarity GCN."""

    def __init__(
        self,
        d_in: int = 512,
        d_model: int = 512,
        max_len: int = 256,
        window_size: int = 8,
        num_heads: int = 1,
        num_layers: int = 1,
        shift_windows: bool = False,
        input_scale: float = 1.0,
        layerscale_init: float = 0.1,
        gcn_temp: float = 1.0,
        gcn_sim_thresh: float = 0.7,
        gcn_residual_init: float = 0.1,
        use_distance_adj: bool = True,
        dropout: float = 0.1,
        l2_norm_input: bool = False,
    ):
        super().__init__()
        self.d_in = d_in
        self.d_model = d_model
        self.max_len = max_len
        self.input_scale = float(input_scale)
        self.l2_norm_input = l2_norm_input

        if d_in == d_model:
            self.input_adapter: nn.Module = nn.Identity()
        else:
            self.input_adapter = nn.Sequential(
                nn.Linear(d_in, d_model),
                nn.LayerNorm(d_model),
            )

        self.pos_emb = nn.Embedding(max_len, d_model)
        nn.init.normal_(self.pos_emb.weight, std=0.002)

        blocks = []
        for layer_idx in range(num_layers):
            shift = (window_size // 2) if (shift_windows and layer_idx % 2 == 1) else 0
            blocks.append(
                MaskedLocalAttentionBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    window_size=window_size,
                    shift_size=shift,
                    dropout=dropout,
                    layerscale_init=layerscale_init,
                )
            )
        self.local_blocks = nn.ModuleList(blocks)
        self.global_gcn = GlobalSimilarityGCN(
            d_model=d_model,
            gcn_temp=gcn_temp,
            sim_thresh=gcn_sim_thresh,
            residual_init=gcn_residual_init,
            use_distance_adj=use_distance_adj,
        )

    def _positional_encoding(self, seq_len: int, device: torch.device) -> torch.Tensor:
        if seq_len <= self.max_len:
            idx = torch.arange(seq_len, device=device)
            return self.pos_emb(idx)  # (T, D)
        w = self.pos_emb.weight.transpose(0, 1).unsqueeze(0)  # (1, D, max_len)
        interp = F.interpolate(w, size=seq_len, mode="linear", align_corners=False)
        return interp.squeeze(0).transpose(0, 1)

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (B, T, D_in)
            valid_mask: (B, T) bool
        Returns:
            x_h: (B, T, D_model) after Local Window Transformer
            x_f: (B, T, D_model) after Global Similarity GCN
        """
        mask_f = valid_mask.unsqueeze(-1).to(x.dtype)
        if self.l2_norm_input:
            x = F.normalize(x, p=2, dim=-1, eps=1e-8) * mask_f
        if self.input_scale != 1.0:
            x = x * self.input_scale
        h = self.input_adapter(x)
        pos = self._positional_encoding(x.size(1), x.device).unsqueeze(0)
        h = (h + pos) * mask_f

        for blk in self.local_blocks:
            h = blk(h, valid_mask)
        x_h = h
        x_f = self.global_gcn(x_h, valid_mask)
        return x_h, x_f
