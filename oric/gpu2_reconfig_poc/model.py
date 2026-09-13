"""Static transformer split into two pipeline partitions, optional Megatron-style TP."""

from __future__ import annotations

from typing import Optional

import torch
import torch.distributed as dist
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


class TPEncoderLayer(nn.Module):
    """Pre-norm encoder block with column/row-parallel QKV, out-proj, and FFN."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        tp_size: int,
        tp_group: Optional[dist.ProcessGroup],
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must divide n_heads={n_heads}")
        if n_heads % tp_size != 0:
            raise ValueError(f"n_heads={n_heads} must divide tp={tp_size}")
        if d_ff % tp_size != 0:
            raise ValueError(f"d_ff={d_ff} must divide tp={tp_size}")
        self.tp_size = tp_size
        self.tp_group = tp_group
        self.n_local_heads = n_heads // tp_size
        self.head_dim = d_model // n_heads
        local_qkv = 3 * self.n_local_heads * self.head_dim
        local_ff = d_ff // tp_size
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, local_qkv, bias=True)
        self.proj = nn.Linear(self.n_local_heads * self.head_dim, d_model, bias=True)
        self.fc1 = nn.Linear(d_model, local_ff, bias=True)
        self.fc2 = nn.Linear(local_ff, d_model, bias=True)

    def _allreduce(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.tp_size > 1 and self.tp_group is not None:
            dist.all_reduce(tensor, group=self.tp_group)
        return tensor

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        bsz, seq, _ = h.shape
        qkv = self.qkv(h).view(bsz, seq, 3, self.n_local_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        ctx = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        ctx = ctx.transpose(1, 2).contiguous().view(bsz, seq, self.n_local_heads * self.head_dim)
        x = x + self._allreduce(self.proj(ctx))
        h = self.norm2(x)
        return x + self._allreduce(self.fc2(torch.nn.functional.gelu(self.fc1(h))))


class TPEncoder(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        n_layers: int,
        tp_size: int,
        tp_group: Optional[dist.ProcessGroup],
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [TPEncoderLayer(d_model, n_heads, d_ff, tp_size, tp_group) for _ in range(n_layers)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


def _body(
    d_model: int,
    n_heads: int,
    d_ff: int,
    n_layers: int,
    tp_size: int,
    tp_group: Optional[dist.ProcessGroup],
) -> nn.Module:
    if tp_size <= 1:
        return TinyEncoder(d_model, n_heads, d_ff, n_layers)
    return TPEncoder(d_model, n_heads, d_ff, n_layers, tp_size, tp_group)


class PipelineFront(nn.Module):
    def __init__(
        self,
        vocab: int,
        d_model: int,
        n_heads: int,
        d_ff: int,
        n_layers: int,
        seq_len: int,
        tp_size: int = 1,
        tp_group: Optional[dist.ProcessGroup] = None,
    ) -> None:
        super().__init__()
        self.tok = nn.Embedding(vocab, d_model)
        self.pos = nn.Embedding(seq_len, d_model)
        self.body = _body(d_model, n_heads, d_ff, n_layers, tp_size, tp_group)
        self.seq_len = seq_len

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        bsz, seq = tokens.shape
        pos = torch.arange(seq, device=tokens.device).unsqueeze(0).expand(bsz, seq)
        return self.body(self.tok(tokens) + self.pos(pos))


class PipelineBack(nn.Module):
    def __init__(
        self,
        vocab: int,
        d_model: int,
        n_heads: int,
        d_ff: int,
        n_layers: int,
        tp_size: int = 1,
        tp_group: Optional[dist.ProcessGroup] = None,
    ) -> None:
        super().__init__()
        self.body = _body(d_model, n_heads, d_ff, n_layers, tp_size, tp_group)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab, bias=False)

    def forward(self, hidden: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits = self.head(self.norm(self.body(hidden)))
        return torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            targets.reshape(-1),
        )


def build_partition(
    pp_rank: int,
    vocab: int,
    d_model: int,
    n_heads: int,
    d_ff: int,
    n_layers: int,
    seq_len: int,
    tp_size: int = 1,
    tp_group: Optional[dist.ProcessGroup] = None,
) -> nn.Module:
    layers_here = n_layers // 2
    if pp_rank == 0:
        return PipelineFront(
            vocab, d_model, n_heads, d_ff, layers_here, seq_len, tp_size=tp_size, tp_group=tp_group
        )
    return PipelineBack(
        vocab, d_model, n_heads, d_ff, n_layers - layers_here, tp_size=tp_size, tp_group=tp_group
    )


def param_checksum(module: nn.Module) -> float:
    total = torch.zeros((), dtype=torch.float64)
    for p in module.parameters():
        total = total + p.detach().double().sum().cpu()
    return float(total.item())
