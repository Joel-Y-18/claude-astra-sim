"""Small static transformer split into two pipeline partitions."""

from __future__ import annotations

import torch
from torch import nn


class TinyEncoder(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, n_layers: int, dropout: float = 0.0) -> None:
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)


class PipelineFront(nn.Module):
    def __init__(self, vocab: int, d_model: int, n_heads: int, d_ff: int, n_layers: int, seq_len: int) -> None:
        super().__init__()
        self.tok = nn.Embedding(vocab, d_model)
        self.pos = nn.Embedding(seq_len, d_model)
        self.body = TinyEncoder(d_model, n_heads, d_ff, n_layers)
        self.seq_len = seq_len

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        bsz, seq = tokens.shape
        pos = torch.arange(seq, device=tokens.device).unsqueeze(0).expand(bsz, seq)
        return self.body(self.tok(tokens) + self.pos(pos))


class PipelineBack(nn.Module):
    def __init__(self, vocab: int, d_model: int, n_heads: int, d_ff: int, n_layers: int) -> None:
        super().__init__()
        self.body = TinyEncoder(d_model, n_heads, d_ff, n_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab, bias=False)

    def forward(self, hidden: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits = self.head(self.norm(self.body(hidden)))
        return torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            targets.reshape(-1),
        )


def build_partition(pp_rank: int, vocab: int, d_model: int, n_heads: int, d_ff: int, n_layers: int, seq_len: int) -> nn.Module:
    layers_here = n_layers // 2
    if pp_rank == 0:
        return PipelineFront(vocab, d_model, n_heads, d_ff, layers_here, seq_len)
    return PipelineBack(vocab, d_model, n_heads, d_ff, n_layers - layers_here)


def param_checksum(module: nn.Module) -> float:
    total = torch.zeros((), dtype=torch.float64)
    for p in module.parameters():
        total = total + p.detach().double().sum().cpu()
    return float(total.item())
