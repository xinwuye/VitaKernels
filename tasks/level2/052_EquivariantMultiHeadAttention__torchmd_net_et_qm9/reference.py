"""VitaKernels: EquivariantMultiHeadAttention (torchmd_net_et_qm9).

Adapted for standalone evaluation with the VitaKernels input contract.
See THIRD_PARTY.md for sources, modifications and applicable notices.
"""

import math


import torch


import torch.nn as nn


import torch.nn.functional as F


def scatter_sum(values, index, dim_size):
    weights = F.one_hot(index, num_classes=dim_size).to(values.dtype).transpose(0, 1)
    flat = values.reshape(values.shape[0], -1)
    out = weights @ flat
    return out.reshape((dim_size,) + values.shape[1:])


class CosineCutoff(nn.Module):
    def __init__(self, cutoff_lower=0.0, cutoff_upper=5.0):
        super().__init__()
        self.cutoff_lower = cutoff_lower
        self.cutoff_upper = cutoff_upper

    def forward(self, distances):
        if self.cutoff_lower > 0.0:
            scaled = 2.0 * (distances - self.cutoff_lower) / (self.cutoff_upper - self.cutoff_lower) + 1.0
            cutoffs = 0.5 * (torch.cos(math.pi * scaled) + 1.0)
            return cutoffs * (distances < self.cutoff_upper) * (distances > self.cutoff_lower)
        cutoffs = 0.5 * (torch.cos(distances * math.pi / self.cutoff_upper) + 1.0)
        return cutoffs * (distances < self.cutoff_upper)


class EquivariantMultiHeadAttention(nn.Module):
    def __init__(
        self,
        hidden_channels,
        num_rbf,
        distance_influence,
        num_heads,
        cutoff_lower,
        cutoff_upper,
        vector_cutoff,
    ):
        super().__init__()
        if hidden_channels % num_heads != 0:
            raise ValueError("hidden_channels must be divisible by num_heads")
        if distance_influence != "both":
            raise ValueError("This task implements the official ET-QM9 distance_influence='both' config")
        self.num_heads = num_heads
        self.hidden_channels = hidden_channels
        self.head_dim = hidden_channels // num_heads
        self.layernorm = nn.LayerNorm(hidden_channels)
        self.act = nn.SiLU()
        self.attn_activation = nn.SiLU()
        self.cutoff = CosineCutoff(cutoff_lower, cutoff_upper)
        self.q_proj = nn.Linear(hidden_channels, hidden_channels)
        self.k_proj = nn.Linear(hidden_channels, hidden_channels)
        self.v_proj = nn.Linear(hidden_channels, hidden_channels * 3)
        self.o_proj = nn.Linear(hidden_channels, hidden_channels * 3)
        self.vec_proj = nn.Linear(hidden_channels, hidden_channels * 3, bias=False)
        self.dk_proj = nn.Linear(num_rbf, hidden_channels)
        self.dv_proj = nn.Linear(num_rbf, hidden_channels * 3)
        self.vector_cutoff = vector_cutoff
        self.reset_parameters()

    def reset_parameters(self):
        self.layernorm.reset_parameters()
        for layer in (self.q_proj, self.k_proj, self.v_proj, self.o_proj, self.dk_proj, self.dv_proj):
            nn.init.xavier_uniform_(layer.weight)
            layer.bias.data.zero_()
        nn.init.xavier_uniform_(self.vec_proj.weight)

    def forward(self, x, vec, edge_index, r_ij, f_ij, d_ij):
        x = self.layernorm(x)
        q = self.q_proj(x).reshape(-1, self.num_heads, self.head_dim)
        k = self.k_proj(x).reshape(-1, self.num_heads, self.head_dim)
        v = self.v_proj(x).reshape(-1, self.num_heads, self.head_dim * 3)
        vec1, vec2, vec3 = torch.split(self.vec_proj(vec), self.hidden_channels, dim=-1)
        vec = vec.reshape(-1, 3, self.num_heads, self.head_dim)
        vec_dot = (vec1 * vec2).sum(dim=1)

        dk = self.act(self.dk_proj(f_ij)).reshape(-1, self.num_heads, self.head_dim)
        dv = self.act(self.dv_proj(f_ij)).reshape(-1, self.num_heads, self.head_dim * 3)
        dx, dvec = self.propagate(edge_index, q, k, v, vec, dk, dv, r_ij, d_ij, x.shape[0])
        dx = dx.reshape(-1, self.hidden_channels)
        dvec = dvec.reshape(-1, 3, self.hidden_channels)

        o1, o2, o3 = torch.split(self.o_proj(dx), self.hidden_channels, dim=1)
        return vec_dot * o2 + o3, vec3 * o1.unsqueeze(1) + dvec

    def propagate(self, edge_index, q, k, v, vec, dk, dv, r_ij, d_ij, num_nodes):
        src, dst = edge_index
        q_i = q.index_select(0, dst)
        k_j = k.index_select(0, src)
        v_j = v.index_select(0, src)
        vec_j = vec.index_select(0, src)

        attn = (q_i * k_j * dk).sum(dim=-1)
        cutoff = self.cutoff(r_ij).unsqueeze(1)
        attn = self.attn_activation(attn)
        if self.vector_cutoff:
            v_j = v_j * cutoff.unsqueeze(2)
        else:
            attn = attn * cutoff
        v_j = v_j * dv
        scalar_msg, vec_msg_1, vec_msg_2 = torch.split(v_j, self.head_dim, dim=2)
        scalar_msg = scalar_msg * attn.unsqueeze(2)
        vector_msg = vec_j * vec_msg_1.unsqueeze(1) + vec_msg_2.unsqueeze(1) * d_ij.unsqueeze(2).unsqueeze(3)
        return scatter_sum(scalar_msg, dst, num_nodes), scatter_sum(vector_msg, dst, num_nodes)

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

class Model(EquivariantMultiHeadAttention):
    def __init__(self, hidden_channels, num_rbf, distance_influence, num_heads, cutoff_lower, cutoff_upper, vector_cutoff):
        super().__init__(hidden_channels=hidden_channels, num_rbf=num_rbf, distance_influence=distance_influence, num_heads=num_heads, cutoff_lower=cutoff_lower, cutoff_upper=cutoff_upper, vector_cutoff=vector_cutoff)
    def forward(self, x, vec, edge_index, r_ij, f_ij, d_ij):
        return super().forward(x, vec, edge_index, r_ij, f_ij, d_ij)


def get_init_inputs():
    return [256, 64, 'both', 8, 0.0, 5.0, True]


def get_inputs():
    return [_make_tensor([48, 256], torch.float32, [256, 1], 'x'), _make_tensor([48, 3, 256], torch.float32, [768, 256, 1], 'vec'), _make_tensor([2, 384], torch.int64, [384, 1], 'edge_index'), _make_tensor([384], torch.float32, [1], 'r_ij'), _make_tensor([384, 64], torch.float32, [64, 1], 'f_ij'), _make_tensor([384, 3], torch.float32, [3, 1], 'd_ij')]
