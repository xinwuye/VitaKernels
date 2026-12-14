"""VitaKernels: ESMStyleLayer (isoformer_official).

Adapted for standalone evaluation with the VitaKernels input contract.
See THIRD_PARTY.md for sources, modifications and applicable notices.
"""
# Copyright 2022 Meta and The HuggingFace Inc. team. All rights reserved.

import math


import torch


import torch.nn as nn


import torch.nn.functional as F


def gelu(x):
    return x * 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))


def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


class RotaryEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, q, k):
        seq_len = k.shape[-2]
        t = torch.arange(seq_len, device=k.device, dtype=self.inv_freq.dtype)
        freqs = torch.einsum("i,j->ij", t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1).to(dtype=q.dtype)
        cos = emb.cos()[None, None, :, :]
        sin = emb.sin()[None, None, :, :]
        return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)


class ESMStyleSelfAttention(nn.Module):
    def __init__(self, hidden_size, num_attention_heads):
        super().__init__()
        if hidden_size % num_attention_heads != 0:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        self.num_attention_heads = num_attention_heads
        self.attention_head_size = hidden_size // num_attention_heads
        self.all_head_size = hidden_size
        self.query = nn.Linear(hidden_size, hidden_size)
        self.key = nn.Linear(hidden_size, hidden_size)
        self.value = nn.Linear(hidden_size, hidden_size)
        self.rotary = RotaryEmbedding(self.attention_head_size)

    def transpose_for_scores(self, x):
        bsz, seq_len, _ = x.shape
        x = x.view(bsz, seq_len, self.num_attention_heads, self.attention_head_size)
        return x.permute(0, 2, 1, 3)

    def forward(self, hidden_states, attention_mask):
        query = self.transpose_for_scores(self.query(hidden_states)) * (self.attention_head_size**-0.5)
        key = self.transpose_for_scores(self.key(hidden_states))
        value = self.transpose_for_scores(self.value(hidden_states))
        query, key = self.rotary(query, key)
        scores = torch.matmul(query, key.transpose(-1, -2))
        scores = scores.masked_fill(attention_mask[:, None, None, :].eq(0), torch.finfo(scores.dtype).min)
        probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(hidden_states.dtype)
        context = torch.matmul(probs, value)
        context = context.permute(0, 2, 1, 3).contiguous()
        return context.view(hidden_states.shape)


class ESMStyleLayer(nn.Module):
    def __init__(self, hidden_size, intermediate_size, num_attention_heads, add_bias_fnn, glu_ffn):
        super().__init__()
        self.glu_ffn = glu_ffn
        self.attention_layer_norm = nn.LayerNorm(hidden_size, eps=1e-12)
        self.self_attention = ESMStyleSelfAttention(hidden_size, num_attention_heads)
        self.attention_output = nn.Linear(hidden_size, hidden_size)
        self.ffn_layer_norm = nn.LayerNorm(hidden_size, eps=1e-12)
        fc1_out = intermediate_size * 2 if glu_ffn else intermediate_size
        self.fc1 = nn.Linear(hidden_size, fc1_out, bias=add_bias_fnn)
        self.fc2 = nn.Linear(intermediate_size, hidden_size, bias=add_bias_fnn)

    def forward(self, x, attention_mask):
        residual = x
        attn = self.self_attention(self.attention_layer_norm(x), attention_mask)
        x = residual + self.attention_output(attn)
        residual = x
        x = self.ffn_layer_norm(x)
        x = self.fc1(x)
        if self.glu_ffn:
            x1, x2 = x.chunk(2, dim=-1)
            x = F.silu(x1) * x2
        else:
            x = gelu(x)
        return residual + self.fc2(x)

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
        storage = torch.zeros(storage_size, dtype=dtype)
    elif dtype.is_floating_point or dtype.is_complex:
        storage = torch.randn(storage_size, dtype=dtype)
    else:
        storage = torch.zeros(storage_size, dtype=dtype)
    return torch.as_strided(storage, size=shape, stride=stride)

class Model(ESMStyleLayer):
    def __init__(self, hidden_size, intermediate_size, num_attention_heads, add_bias_fnn, glu_ffn):
        super().__init__(hidden_size=hidden_size, intermediate_size=intermediate_size, num_attention_heads=num_attention_heads, add_bias_fnn=add_bias_fnn, glu_ffn=glu_ffn)
    def forward(self, x, attention_mask):
        return super().forward(x, attention_mask)


def get_init_inputs():
    return [768, 3072, 16, False, True]


def get_inputs():
    return [_make_tensor([1, 64, 768], torch.float32, [49152, 768, 1], 'x'), _make_tensor([1, 64], torch.int64, [64, 1], 'attention_mask')]
