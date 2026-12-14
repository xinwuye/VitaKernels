"""VitaKernels: SequenceToPairBlock (alphagenome_pytorch_community).

Adapted for standalone evaluation with the VitaKernels input contract.
See THIRD_PARTY.md for sources, modifications and applicable notices.
"""

from __future__ import annotations

import math


import torch


import torch.nn as nn


import torch.nn.functional as F


class Pool1d(nn.Module):
    """SAME-padded 1D pooling from the AlphaGenome PyTorch source."""

    def __init__(self, kernel_size: int, stride: int = None, method: str = "max"):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride if stride is not None else kernel_size
        self.method = method

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_size = x.shape[-1]
        output_size = (input_size + self.stride - 1) // self.stride
        pad_total = max(
            (output_size - 1) * self.stride + self.kernel_size - input_size,
            0,
        )
        pad_left = pad_total // 2
        pad_right = pad_total - pad_left

        if pad_total > 0:
            x = F.pad(x, (pad_left, pad_right))

        if self.method == "max":
            return F.max_pool1d(x, kernel_size=self.kernel_size, stride=self.stride)
        if self.method in ["avg", "mean"]:
            return F.avg_pool1d(x, kernel_size=self.kernel_size, stride=self.stride)
        raise NotImplementedError(f"Pooling method {self.method} not implemented")


class LayerNorm(nn.Module):
    """Layer normalization from the AlphaGenome PyTorch source."""

    def __init__(
        self,
        normalized_shape,
        eps: float = 1e-5,
        elementwise_affine: bool = True,
        rms_norm: bool = False,
    ):
        super().__init__()
        if isinstance(normalized_shape, int):
            normalized_shape = (normalized_shape,)
        self.normalized_shape = getattr(normalized_shape, "tuple", lambda: normalized_shape)()
        self.eps = eps
        self.elementwise_affine = elementwise_affine
        self.rms_norm = rms_norm

        if self.elementwise_affine:
            self.weight = nn.Parameter(torch.ones(self.normalized_shape))
            self.bias = nn.Parameter(torch.zeros(self.normalized_shape))
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        dims = tuple(range(x.ndim - len(self.normalized_shape), x.ndim))

        if self.rms_norm:
            variance = torch.mean(x.float() ** 2, dim=dims, keepdim=True)
            inv = torch.rsqrt(variance + self.eps).to(input_dtype)
            x_norm = x * inv
        else:
            mean = torch.mean(x.float(), dim=dims, keepdim=True)
            x_centered = x - mean.to(input_dtype)
            variance = torch.mean(x_centered.float() ** 2, dim=dims, keepdim=True)
            inv = torch.rsqrt(variance + self.eps).to(input_dtype)
            x_norm = x_centered * inv

        if self.elementwise_affine:
            return x_norm * self.weight + self.bias
        return x_norm


_MAX_RELATIVE_DISTANCE = 8192


def _shift(x, query_length, key_length):
    """Shifts the diagonal of a 2D array, PyTorch equivalent."""
    # x: (..., query_length, query_length + key_length)
    shape = x.shape
    batch_shape = shape[:-2]
    n_rows = shape[-2]
    n_diags = shape[-1]

    # Reshape to (..., n_diags, n_rows)
    x = x.view(*batch_shape, n_diags, n_rows)
    # Drop first row (originally first diag)
    x = x[..., 1:, :]
    # Reshape back to (..., n_rows, n_diags - 1)
    x = x.view(*batch_shape, n_rows, n_diags - 1)
    # Return first key_length columns
    return x[..., :key_length]


def _central_mask_features(distances, feature_size, seq_length):
    """Positional features using exponentially-spaced central mask.

    Matches JAX: alphagenome_research.model.attention._central_mask_features

    JAX formula:
        center_widths = jnp.arange(feature_size) + jnp.geomspace(
            1, seq_length - feature_size + 1, feature_size, endpoint=False
        )
    """
    device = distances.device
    dtype = torch.float32

    # Compute geomspace(1, seq_length - feature_size + 1, feature_size, endpoint=False)
    # geomspace with endpoint=False: values[i] = start * (end/start)^(i/n)
    start = 1.0
    end = float(seq_length - feature_size + 1)

    log_start = math.log(start)
    log_end = math.log(end)
    log_step = (log_end - log_start) / feature_size  # endpoint=False

    exponents = torch.arange(feature_size, device=device, dtype=dtype) * log_step
    geomspace_values = torch.exp(torch.tensor(log_start, device=device, dtype=dtype) + exponents)

    # JAX: center_widths = jnp.arange(feature_size) + jnp.geomspace(...)
    center_widths = torch.arange(feature_size, device=device, dtype=dtype) + geomspace_values

    # center_widths: (feature_size,)
    # distances: (...)
    # Output: (..., feature_size)
    return (center_widths > distances.unsqueeze(-1)).to(dtype)


class SequenceToPairBlock(nn.Module):
    def __init__(self, d_model, pair_dim=128):
        super().__init__()
        self.d_model = d_model

        # 32 heads * 128 dim = 4096 params for q/k internal?
        # JAX uses hardcoded 32*128.
        self.num_heads = 32
        self.head_dim = 128

        self.pool = Pool1d(kernel_size=16, stride=16, method='mean')
        self.norm_seq2pair = LayerNorm(d_model, rms_norm=True)

        self.linear_q = nn.Linear(d_model, self.num_heads * self.head_dim, bias=False)
        self.linear_k = nn.Linear(d_model, self.num_heads * self.head_dim, bias=False)

        # Relative positions features -> 2*32 -> ...
        self.linear_pos_features = nn.Linear(2 * self.num_heads, self.num_heads * self.head_dim)

        self.q_r_bias = nn.Parameter(torch.zeros(1, 1, self.num_heads, self.head_dim))
        self.k_r_bias = nn.Parameter(torch.zeros(1, 1, self.num_heads, self.head_dim))

        self.linear_y_q = nn.Linear(d_model, self.head_dim, bias=False)
        self.linear_y_k = nn.Linear(d_model, self.head_dim, bias=False)

        self.linear_pair = nn.Linear(self.num_heads, self.head_dim)

    def forward(self, x):
        # x: (B, S, D) - NLC format
        # Pool1d expects NCL, so transpose around pool call
        x_pooled = self.pool(x.transpose(1, 2)).transpose(1, 2)
        x_norm = self.norm_seq2pair(x_pooled)

        B, S_prime, _ = x_norm.shape

        q = self.linear_q(x_norm).view(B, S_prime, self.num_heads, self.head_dim)
        k = self.linear_k(x_norm).view(B, S_prime, self.num_heads, self.head_dim)

        # Relative positions (computed in float32 for precision, then cast to model dtype)
        range_vec = torch.arange(-S_prime, S_prime, device=x.device, dtype=torch.float32)
        pos_feat = _central_mask_features(torch.abs(range_vec), self.num_heads, _MAX_RELATIVE_DISTANCE // 16)
        sign = torch.sign(range_vec).unsqueeze(-1)
        pos_feat = torch.cat([pos_feat, sign * pos_feat], dim=-1) # (2S', 64)
        pos_feat = pos_feat.to(x.dtype)  # Match model dtype

        pos_encoding = self.linear_pos_features(pos_feat).view(2 * S_prime, self.num_heads, self.head_dim)

        term_q = torch.einsum('bqhc,phc->bhqp', q + self.q_r_bias, pos_encoding)
        term_k = torch.einsum('bkhc,phc->bhkp', k + self.k_r_bias, pos_encoding)

        rel_q_a = _shift(term_q, S_prime, S_prime)
        rel_k_a = _shift(term_k, S_prime, S_prime)

        rel_q_a = rel_q_a.permute(0, 2, 3, 1) # (B, S', S', H)
        rel_k_a = rel_k_a.permute(0, 3, 2, 1) # (B, S', S', H) from bhkp -> bpkh logic

        a = torch.einsum('bqhc,bkhc->bqkh', q, k) # (B, S', S', H)
        a = a + 0.5 * (rel_q_a + rel_k_a)

        # y branches
        x_gelu = F.gelu(x_norm)
        y_q = self.linear_y_q(x_gelu)
        y_k = self.linear_y_k(x_gelu)

        pair_act = self.linear_pair(a) + y_q.unsqueeze(2) + y_k.unsqueeze(1)
        return pair_act

import argparse
import functools
import torch


class _Config(dict):
    def __getattr__(self, name):
        return self.get(name)


def _make_tensor(shape, dtype, stride, name):
    if not shape:
        storage_size = 1
    else:
        storage_size = 1 + sum((size - 1) * step for size, step in zip(shape, stride))
    if "edge_index" in name and len(shape) == 2 and shape[0] == 2:
        storage = torch.zeros(storage_size, dtype=dtype)
        result = torch.as_strided(storage, size=shape, stride=stride)
        result[0].zero_()
        result[1].fill_(1)
        return result
    if dtype == torch.bool:
        storage = torch.ones(storage_size, dtype=dtype)
    elif dtype.is_floating_point or dtype.is_complex:
        storage = torch.randn(storage_size, dtype=dtype)
    else:
        storage = torch.zeros(storage_size, dtype=dtype)
    return torch.as_strided(storage, size=shape, stride=stride)


def _make_dgl_graph(num_nodes):
    src = torch.arange(num_nodes).repeat_interleave(num_nodes - 1)
    dst = torch.cat([
        torch.cat((torch.arange(i), torch.arange(i + 1, num_nodes)))
        for i in range(num_nodes)
    ])
    graph = dgl.graph((src, dst), num_nodes=num_nodes)
    graph.edata["rel_pos"] = torch.randn(graph.num_edges(), 3)
    return graph


def _make_rigid(shape):
    return Rigid.identity(shape, dtype=torch.float32, device=torch.device("cpu"), requires_grad=False)

class Model(SequenceToPairBlock):
    def __init__(self, d_model, pair_dim):
        super().__init__(d_model=d_model, pair_dim=pair_dim)
    def forward(self, x):
        return super().forward(x)

def get_init_inputs():
    return [1536, 128]


def get_inputs():
    return [_make_tensor([1, 64, 1536], torch.float32, [98304, 1, 64], 'x')]
