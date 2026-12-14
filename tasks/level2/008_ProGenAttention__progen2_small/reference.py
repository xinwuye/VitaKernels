"""VitaKernels: ProGenAttention (progen2_small).

Adapted for standalone evaluation with the VitaKernels input contract.
See THIRD_PARTY.md for sources, modifications and applicable notices.
"""

import torch


import torch.nn as nn


import torch.nn.functional as F


def rotate_every_two(x):
    x1 = x[:, :, :, ::2]
    x2 = x[:, :, :, 1::2]
    return torch.stack((-x2, x1), dim=-1).flatten(-2)


def fixed_pos_embedding(x, seq_len):
    dim = x.shape[-1]
    inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 2, device=x.device, dtype=torch.float32) / dim))
    sinusoid_inp = torch.einsum("i,j->ij", torch.arange(seq_len, device=x.device, dtype=torch.float32), inv_freq)
    return torch.sin(sinusoid_inp), torch.cos(sinusoid_inp)


def apply_rotary_pos_emb(x, sincos, offset=0):
    sin, cos = (
        t[None, offset : x.shape[1] + offset, None, :].repeat_interleave(2, dim=3)
        for t in sincos
    )
    return (x * cos) + (rotate_every_two(x) * sin)


class ProGenAttention(nn.Module):
    def __init__(self, n_positions, n_ctx, n_embd, n_head, rotary_dim):
        super().__init__()
        if n_embd % n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")
        if n_head % 8 != 0:
            raise ValueError("ProGen official tensor-parallel split requires n_head divisible by 8")

        self.embed_dim = n_embd
        self.num_attention_heads = n_head
        self.head_dim = n_embd // n_head
        self.rotary_dim = min(rotary_dim, n_ctx // n_head) if rotary_dim is not None else None
        self.mp_num = 8

        causal = torch.tril(torch.ones((n_positions, n_positions), dtype=torch.bool))
        self.register_buffer("bias", causal.view(1, 1, n_positions, n_positions), persistent=False)
        self.register_buffer("masked_bias", torch.tensor(-1e9), persistent=False)
        self.register_buffer("scale_attn", torch.sqrt(torch.tensor(self.head_dim, dtype=torch.float32)), persistent=False)

        self.qkv_proj = nn.Linear(n_embd, n_embd * 3, bias=False)
        self.out_proj = nn.Linear(n_embd, n_embd, bias=False)

    def _split_heads(self, x):
        x = x.reshape(x.shape[:-1] + (self.num_attention_heads // self.mp_num, self.head_dim))
        return x.reshape(x.shape[:-3] + (-1, self.head_dim))

    def _merge_heads(self, x):
        x = x.permute(0, 2, 1, 3).contiguous()
        return x.view(x.size(0), x.size(1), self.num_attention_heads * self.head_dim)

    def forward(self, hidden_states, attention_mask):
        qkv = self.qkv_proj(hidden_states)
        qkv_split = qkv.reshape(qkv.shape[:-1] + (self.mp_num, -1))
        local_dim = self.head_dim * self.num_attention_heads // self.mp_num
        query, value, key = torch.split(qkv_split, local_dim, dim=-1)

        query = self._split_heads(query)
        key = self._split_heads(key)
        value = self._split_heads(value).permute(0, 2, 1, 3)

        seq_len = key.shape[1]
        if self.rotary_dim is not None:
            k_rot, k_pass = key[:, :, :, : self.rotary_dim], key[:, :, :, self.rotary_dim :]
            q_rot, q_pass = query[:, :, :, : self.rotary_dim], query[:, :, :, self.rotary_dim :]
            sincos = fixed_pos_embedding(k_rot, seq_len)
            key = torch.cat([apply_rotary_pos_emb(k_rot, sincos), k_pass], dim=-1)
            query = torch.cat([apply_rotary_pos_emb(q_rot, sincos), q_pass], dim=-1)
        else:
            sincos = fixed_pos_embedding(key, seq_len)
            key = apply_rotary_pos_emb(key, sincos)
            query = apply_rotary_pos_emb(query, sincos)

        key = key.permute(0, 2, 1, 3)
        query = query.permute(0, 2, 1, 3)

        attn_weights = torch.matmul(query.to(torch.float32), key.to(torch.float32).transpose(-1, -2))
        attn_weights = attn_weights / self.scale_attn
        causal_mask = self.bias[:, :, :seq_len, :seq_len]
        attn_weights = torch.where(causal_mask, attn_weights, self.masked_bias.to(attn_weights.dtype))
        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask
        attn_weights = F.softmax(attn_weights, dim=-1).to(value.dtype)
        attn_output = torch.matmul(attn_weights, value)
        attn_output = self._merge_heads(attn_output)
        return self.out_proj(attn_output)


seq_len = 64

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

class Model(ProGenAttention):
    def __init__(self, n_positions, n_ctx, n_embd, n_head, rotary_dim):
        super().__init__(n_positions=n_positions, n_ctx=n_ctx, n_embd=n_embd, n_head=n_head, rotary_dim=rotary_dim)
    def forward(self, hidden_states, attention_mask):
        return super().forward(hidden_states, attention_mask)


def get_init_inputs():
    return [1024, 1024, 1024, 16, 32]


def get_inputs():
    return [_make_tensor([1, 64, 1024], torch.float32, [65536, 1024, 1], 'hidden_states'), _make_tensor([1, 1, 1, 64], torch.float32, [64, 64, 64, 1], 'attention_mask')]
