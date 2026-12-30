"""LLM Anomaly Attribute Guidance (AAT) and Cross-Modal Enhancement (Paper Fig. 1, Sec 3.1)."""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossModalAttrModule(nn.Module):
    """Fuses category text embeddings X_lang and LLM attribute embeddings X_aux,
    then computes temperature-scaled cross-modal probabilities q^l on the (C+1) simplex.
    """

    def __init__(
        self,
        num_classes: int,
        d_model: int = 512,
        use_aat: bool = True,
        logit_scale_init: float = 14.2857,
        aat_init_alpha: float = 0.25,
        x_lang: torch.Tensor | None = None,
        x_aux: torch.Tensor | None = None,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.d_model = d_model
        self.use_aat = use_aat

        if x_lang is None:
            x_lang = F.normalize(torch.randn(num_classes, d_model), p=2, dim=-1)
        else:
            x_lang = F.normalize(x_lang.detach().float(), p=2, dim=-1)

        if x_aux is None:
            x_aux = F.normalize(torch.randn(num_classes, d_model), p=2, dim=-1)
        else:
            x_aux = F.normalize(x_aux.detach().float(), p=2, dim=-1)

        if x_lang.shape != (num_classes, d_model) or x_aux.shape != (num_classes, d_model):
            raise ValueError(
                f"Expected text embeddings of shape ({num_classes}, {d_model}), "
                f"got x_lang={tuple(x_lang.shape)}, x_aux={tuple(x_aux.shape)}"
            )

        self.register_buffer("x_lang", x_lang)
        self.register_buffer("x_aux", x_aux)

        if use_aat:
            # Cross-modal enhancement fusing [X_lang, X_aux] -> residual in R^512
            self.fusion_mlp = nn.Sequential(
                nn.Linear(d_model * 2, d_model),
                nn.GELU(),
                nn.Linear(d_model, d_model),
            )
            # Small initialization preserves zero-shot CLIP alignment at step 0
            nn.init.normal_(self.fusion_mlp[-1].weight, std=0.01)
            nn.init.zeros_(self.fusion_mlp[-1].bias)
            self.attr_blend = nn.Parameter(torch.tensor(float(aat_init_alpha), dtype=torch.float32))
            self.fusion_gate = nn.Parameter(torch.tensor(0.1, dtype=torch.float32))
        else:
            # Lightweight text refinement using only category prompts (no LLM attributes)
            self.text_refine = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.GELU(),
                nn.Linear(d_model, d_model),
            )
            nn.init.normal_(self.text_refine[-1].weight, std=0.01)
            nn.init.zeros_(self.text_refine[-1].bias)
            self.fusion_gate = nn.Parameter(torch.tensor(0.1, dtype=torch.float32))

        self.log_logit_scale = nn.Parameter(
            torch.tensor(math.log(max(1.0, float(logit_scale_init))), dtype=torch.float32)
        )

    def set_text_embeddings(self, x_lang: torch.Tensor, x_aux: torch.Tensor) -> None:
        self.x_lang.copy_(F.normalize(x_lang.detach().to(self.x_lang.device, dtype=self.x_lang.dtype), p=2, dim=-1))
        self.x_aux.copy_(F.normalize(x_aux.detach().to(self.x_aux.device, dtype=self.x_aux.dtype), p=2, dim=-1))

    def get_text_features(self) -> torch.Tensor:
        """Compute L2-normalized category text prototypes X_text in R^{(C+1) x D}."""
        if self.use_aat:
            alpha = torch.sigmoid(self.attr_blend) * 0.5  # bounded blend in (0, 0.5)
            base = (1.0 - alpha) * self.x_lang + alpha * self.x_aux
            delta = self.fusion_mlp(torch.cat([self.x_lang, self.x_aux], dim=-1))
            x_text = base + self.fusion_gate * delta
        else:
            delta = self.text_refine(self.x_lang)
            x_text = self.x_lang + self.fusion_gate * delta
        return F.normalize(x_text, p=2, dim=-1, eps=1e-8)

    def forward(
        self,
        x_f: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            x_f: (B, T, D) visual features.
            valid_mask: (B, T) bool.
        Returns:
            q_l: (B, T, C+1) probability distribution over classes (zeroed on padding).
            logits_l: (B, T, C+1) temperature-scaled cosine logits (zeroed on padding).
            x_text: (C+1, D) normalized enhanced text features.
        """
        x_text = self.get_text_features()  # (C+1, D)
        v_norm = F.normalize(x_f, p=2, dim=-1, eps=1e-8)
        cos_sim = torch.matmul(v_norm, x_text.transpose(0, 1))  # (B, T, C+1)
        scale = self.log_logit_scale.exp().clamp(min=1.0, max=50.0)
        logits_l = scale * cos_sim
        q_l = torch.softmax(logits_l, dim=-1)

        mask_f = valid_mask.unsqueeze(-1).to(x_f.dtype)
        return q_l * mask_f, logits_l * mask_f, x_text
