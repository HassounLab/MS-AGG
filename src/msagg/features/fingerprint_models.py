"""Architectures for the released MS-AGG fingerprint checkpoints."""

import torch
from torch import nn


class MultiFPMapperR3(nn.Module):
    """Predicts an 8192-bit Morgan radius-3 fingerprint.

    Keeps original 2048-bit Morgan, MACCS, FCFP heads as auxiliary tasks.
    """

    def __init__(
        self, d_in=1024, d_model=512, n_heads=8, n_layers=4, dropout=0.1, n_meta=14
    ):
        super().__init__()
        self.input_proj = nn.Linear(d_in, d_model)
        self.input_ln = nn.LayerNorm(d_model)
        self.meta_proj = nn.Sequential(
            nn.Linear(n_meta, d_model), nn.LayerNorm(d_model), nn.GELU()
        )
        self.cls = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.out_ln = nn.LayerNorm(d_model)
        # Main: Morgan r=3 / 8192 (new)
        self.head_morgan_r3 = nn.Sequential(
            nn.Linear(d_model, 2 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * d_model, 8192),
        )
        self.head_morgan = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 2048),
        )
        self.head_maccs = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 167),
        )
        self.head_fcfp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 2048),
        )

    def forward(self, tokens, mask, meta):
        B, P, _ = tokens.shape
        x = self.input_proj(tokens.float())
        x = self.input_ln(x)
        meta_token = self.meta_proj(meta).unsqueeze(1)
        cls = self.cls.expand(B, -1, -1)
        x = torch.cat([cls, meta_token, x], dim=1)
        kpm = torch.cat(
            [torch.zeros(B, 2, dtype=torch.bool, device=x.device), (mask == 0)], dim=1
        )
        out = self.encoder(x, src_key_padding_mask=kpm)
        h = self.out_ln(out[:, 0])
        return (
            self.head_morgan_r3(h),
            self.head_morgan(h),
            self.head_maccs(h),
            self.head_fcfp(h),
        )


class MultiFPMapperAvalon(nn.Module):
    """Like MultiFPMapperR3 but with an extra Avalon-4096 head (main target)."""

    def __init__(
        self, d_in=1024, d_model=512, n_heads=8, n_layers=4, dropout=0.1, n_meta=14
    ):
        super().__init__()
        self.input_proj = nn.Linear(d_in, d_model)
        self.input_ln = nn.LayerNorm(d_model)
        self.meta_proj = nn.Sequential(
            nn.Linear(n_meta, d_model), nn.LayerNorm(d_model), nn.GELU()
        )
        self.cls = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.out_ln = nn.LayerNorm(d_model)
        # Main: Avalon 4096 (NEW)
        self.head_avalon = nn.Sequential(
            nn.Linear(d_model, 2 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * d_model, 4096),
        )
        self.head_morgan_r3 = nn.Sequential(
            nn.Linear(d_model, 2 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * d_model, 8192),
        )
        self.head_morgan = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 2048),
        )
        self.head_maccs = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 167),
        )
        self.head_fcfp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 2048),
        )

    def forward(self, tokens, mask, meta):
        B, P, _ = tokens.shape
        x = self.input_proj(tokens.float())
        x = self.input_ln(x)
        meta_token = self.meta_proj(meta).unsqueeze(1)
        cls = self.cls.expand(B, -1, -1)
        x = torch.cat([cls, meta_token, x], dim=1)
        kpm = torch.cat(
            [torch.zeros(B, 2, dtype=torch.bool, device=x.device), (mask == 0)], dim=1
        )
        out = self.encoder(x, src_key_padding_mask=kpm)
        h = self.out_ln(out[:, 0])
        return (
            self.head_avalon(h),
            self.head_morgan_r3(h),
            self.head_morgan(h),
            self.head_maccs(h),
            self.head_fcfp(h),
        )


class MultiFPMapperDiverse(nn.Module):
    """7-head predictor with Kendall uncertainty weighting."""

    def __init__(
        self,
        d_in=1024,
        d_model=512,
        n_heads=8,
        n_layers=4,
        dropout=0.1,
        n_meta=14,
        n_tasks=7,
    ):
        super().__init__()
        self.input_proj = nn.Linear(d_in, d_model)
        self.input_ln = nn.LayerNorm(d_model)
        self.meta_proj = nn.Sequential(
            nn.Linear(n_meta, d_model), nn.LayerNorm(d_model), nn.GELU()
        )
        self.cls = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.out_ln = nn.LayerNorm(d_model)
        # Heads
        self.head_morgan_r3 = nn.Sequential(
            nn.Linear(d_model, 2 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * d_model, 8192),
        )
        self.head_morgan = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 2048),
        )
        self.head_maccs = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 167),
        )
        self.head_fcfp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 2048),
        )
        # New heads
        self.head_ap = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 2048),
        )
        self.head_tt = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 2048),
        )
        self.head_rdk = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 2048),
        )
        # Kendall uncertainty: log-variance per task. Init at 0 (equal weighting).
        self.log_vars = nn.Parameter(torch.zeros(n_tasks))

    def forward(self, tokens, mask, meta):
        B, P, _ = tokens.shape
        x = self.input_proj(tokens.float())
        x = self.input_ln(x)
        meta_token = self.meta_proj(meta).unsqueeze(1)
        cls = self.cls.expand(B, -1, -1)
        x = torch.cat([cls, meta_token, x], dim=1)
        kpm = torch.cat(
            [torch.zeros(B, 2, dtype=torch.bool, device=x.device), (mask == 0)], dim=1
        )
        out = self.encoder(x, src_key_padding_mask=kpm)
        h = self.out_ln(out[:, 0])
        return (
            self.head_morgan_r3(h),
            self.head_morgan(h),
            self.head_maccs(h),
            self.head_fcfp(h),
            self.head_ap(h),
            self.head_tt(h),
            self.head_rdk(h),
        )
