"""VitaKernels: MHABlock (alphagenome_pytorch_community).

Adapted for standalone evaluation with the VitaKernels input contract.
See THIRD_PARTY.md for sources, modifications and applicable notices.
"""

from __future__ import annotations

import math


import torch


import torch.nn as nn


class RMSBatchNorm(nn.Module):
    """RMS batch normalization from the AlphaGenome PyTorch source."""

    def __init__(
        self,
        num_features: int = 0,
        channels: int = 0,
        eps: float = 1e-5,
        channels_last: bool = False,
    ):
        super().__init__()
        num_features = num_features or channels
        if num_features == 0:
            raise ValueError("Must provide num_features or channels")
        self.num_features = num_features
        self.eps = eps
        self.channels_last = channels_last
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))
        self.register_buffer("running_var", torch.ones(num_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        inv = self.weight * torch.rsqrt(self.running_var + self.eps).to(x.dtype)
        if self.channels_last:
            return x * inv + self.bias
        return x * inv.view(1, -1, 1) + self.bias.view(1, -1, 1)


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


def _apply_rope_inplace(x, cos_theta, sin_theta):
    """Memory-efficient in-place RoPE application.

    Only allocates 0.5x extra memory (vs 2x in standard implementation).
    Modifies x in-place and returns it.

    Args:
        x: Input tensor (B, S, H, C)
        cos_theta: Cosine of rotation angles (B, S, 1, C)
        sin_theta: Sine of rotation angles (B, S, 1, C)

    Returns:
        x modified in-place with RoPE applied
    """
    # Clone even positions before overwriting (0.5x memory overhead)
    x_even = x[..., ::2].clone()

    # Compute and write new even values in-place
    # RoPE formula for even indices: x_even * cos - x_odd * sin
    x[..., ::2] = x_even * cos_theta[..., ::2] - x[..., 1::2] * sin_theta[..., ::2]

    # Compute and write new odd values in-place (uses saved x_even)
    # RoPE formula for odd indices: x_even * sin + x_odd * cos
    x[..., 1::2] = x_even * sin_theta[..., 1::2] + x[..., 1::2] * cos_theta[..., 1::2]

    return x


def apply_rope(x, positions=None, max_position=_MAX_RELATIVE_DISTANCE, inplace=False):
    """Applies Rotary Position Embeddings to the input tensor.

    Matches JAX: alphagenome_research.model.attention.apply_rope

    All computations use the input dtype (x.dtype), matching JAX behavior.
    When using DtypePolicy.mixed_precision(), this means RoPE computes in bfloat16.
    When using DtypePolicy.full_float32(), this means RoPE computes in float32.

    Args:
        x: Input tensor (B, S, H, C)
        positions: Optional position indices (B, S)
        max_position: Maximum position for frequency calculation
        inplace: If True, use memory-efficient in-place implementation.
                 Reduces memory overhead from ~2x to ~0.5x but modifies x in-place.

    Returns:
        Tensor with RoPE applied. If inplace=True, returns the same tensor (modified).
    """
    # x: (B, S, H, C)
    B, S, H, C = x.shape
    compute_dtype = x.dtype  # Match JAX: use input dtype for all RoPE ops

    if positions is None:
        positions = torch.arange(S, device=x.device, dtype=compute_dtype).unsqueeze(0)  # (1, S)
    elif positions.dtype != compute_dtype:
        positions = positions.to(compute_dtype)

    num_freq = C // 2
    # JAX geomspace equivalent: geomspace(1, max_position - num_freq + 1, num_freq).
    # Use torch.exp(linspace * log(base)) instead of torch.logspace so this stays
    # on-device on MPS, which lacks an aten::logspace.out kernel (pytorch/pytorch#141287).
    # Compute in float32 and cast the sum (matching JAX's .astype).
    log_end = math.log10(max_position - num_freq + 1)
    base_freqs = torch.exp(
        torch.linspace(0.0, log_end, steps=num_freq,
                       device=x.device, dtype=torch.float32) * math.log(10.0)
    )
    denom = (torch.arange(num_freq, device=x.device, dtype=torch.float32) + base_freqs).to(compute_dtype)
    inv_freq = 1.0 / denom

    theta = torch.einsum('bs,f->bsf', positions, inv_freq)
    theta = torch.repeat_interleave(theta, 2, dim=-1).unsqueeze(2)  # (B, S, 1, C)

    cos_theta = torch.cos(theta)
    sin_theta = torch.sin(theta)

    if inplace:
        return _apply_rope_inplace(x, cos_theta, sin_theta)
    else:
        x_rotated = torch.stack([-x[..., 1::2], x[..., ::2]], dim=-1).flatten(start_dim=-2)
        return x * cos_theta + x_rotated * sin_theta


class MHABlock(nn.Module):
    """Multi-Head Attention block.

    Matches JAX: alphagenome_research.model.attention.MHABlock

    JAX uses precision=BF16_BF16_F32 for attention, meaning:
    - Inputs in bfloat16
    - Accumulation in float32
    - Output cast back to input dtype
    """
    def __init__(self, d_model):
        super().__init__()
        self.norm = RMSBatchNorm(d_model, channels_last=True)
        self.q_proj = nn.Linear(d_model, 8 * 128, bias=False)
        self.norm_q = LayerNorm(128)
        self.k_proj = nn.Linear(d_model, 128, bias=False)
        self.norm_k = LayerNorm(128)
        self.v_proj = nn.Linear(d_model, 192, bias=False)
        self.norm_v = LayerNorm(192)
        self.final_norm = RMSBatchNorm(d_model, channels_last=True)
        self.linear_embedding = nn.Linear(8 * 192, d_model)
        # nn.Module allows registering forward hooks to extract attn weights
        # e.g.: mha.attn_softmax.register_forward_hook(...)
        self.attn_softmax = nn.Softmax(dim=-1)

    def forward(self, x, attention_bias, compute_dtype=None):
        B, S, D = x.shape
        if compute_dtype is None:
            compute_dtype = x.dtype

        # Cast to compute dtype
        x = x.to(compute_dtype)

        h = self.norm(x)

        q = self.norm_q(self.q_proj(h).view(B, S, 8, 128))
        k = self.norm_k(self.k_proj(h).view(B, S, 1, 128))
        v = self.norm_v(self.v_proj(h).view(B, S, 1, 192))

        q = apply_rope(q, inplace=True)
        k = apply_rope(k, inplace=True)

        q_t = q.permute(0, 2, 1, 3)  # (B, 8, S, C)
        k_t = k.permute(0, 2, 1, 3)  # (B, 1, S, C)

        # Attention logits: bf16 matmul then cast to f32 (matches JAX BF16_BF16_F32)
        # JAX uses precision=BF16_BF16_F32: bf16 inputs, f32 accumulation, f32 output
        att = torch.matmul(q_t, k_t.transpose(-2, -1)).float()  # (B, 8, S, S)
        att = att / math.sqrt(128.0)

        if attention_bias is not None:
            att = att + attention_bias.float()

        logits_soft_cap = 5.0
        att = torch.tanh(att / logits_soft_cap) * logits_soft_cap

        attn_weights = self.attn_softmax(att)

        # Value projection: bf16 matmul then cast back to compute dtype
        v_t = v.permute(0, 2, 1, 3)
        y = torch.matmul(attn_weights.to(compute_dtype), v_t).float()  # (B, 8, S, 192)
        y = y.to(compute_dtype)
        y = y.permute(0, 2, 1, 3).reshape(B, S, -1)

        y = self.linear_embedding(y)
        return self.final_norm(y)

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

class Model(MHABlock):
    def __init__(self, d_model):
        super().__init__(d_model=d_model)
    def forward(self, x, attention_bias, compute_dtype):
        return super().forward(x, attention_bias, compute_dtype=compute_dtype)

def get_init_inputs():
    return [1536]


def get_inputs():
    return [_make_tensor([1, 64, 1536], torch.float32, [98304, 1, 64], 'x'), _make_tensor([1, 8, 64, 64], torch.float32, [32768, 1, 512, 8], 'attention_bias'), torch.float32]
