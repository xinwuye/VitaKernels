"""VitaKernels: NeighborEmbedding (torchmd_net_et_qm9).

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


class NeighborEmbedding(nn.Module):
    def __init__(self, hidden_channels, num_rbf, cutoff_lower, cutoff_upper, max_z):
        super().__init__()
        self.embedding = nn.Embedding(max_z, hidden_channels)
        self.distance_proj = nn.Linear(num_rbf, hidden_channels)
        self.combine = nn.Linear(hidden_channels * 2, hidden_channels)
        self.cutoff = CosineCutoff(cutoff_lower, cutoff_upper)
        self.reset_parameters()

    def reset_parameters(self):
        self.embedding.reset_parameters()
        nn.init.xavier_uniform_(self.distance_proj.weight)
        nn.init.xavier_uniform_(self.combine.weight)
        self.distance_proj.bias.data.zero_()
        self.combine.bias.data.zero_()

    def forward(self, z, x, edge_index, edge_weight, edge_attr):
        mask = edge_index[0] != edge_index[1]
        if not mask.all():
            edge_index = edge_index[:, mask]
            edge_weight = edge_weight[mask]
            edge_attr = edge_attr[mask]
        weights = self.distance_proj(edge_attr) * self.cutoff(edge_weight).view(-1, 1)
        neighbor_types = self.embedding(z)
        msg = weights * neighbor_types.index_select(0, edge_index[1])
        x_neighbors = scatter_sum(msg, edge_index[0], z.shape[0])
        return self.combine(torch.cat([x, x_neighbors], dim=1))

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

class Model(NeighborEmbedding):
    def __init__(self, hidden_channels, num_rbf, cutoff_lower, cutoff_upper, max_z):
        super().__init__(hidden_channels=hidden_channels, num_rbf=num_rbf, cutoff_lower=cutoff_lower, cutoff_upper=cutoff_upper, max_z=max_z)
    def forward(self, z, x, edge_index, edge_weight, edge_attr):
        return super().forward(z, x, edge_index, edge_weight, edge_attr)


def get_init_inputs():
    return [256, 64, 0.0, 5.0, 100]


def get_inputs():
    return [_make_tensor([48], torch.int64, [1], 'z'), _make_tensor([48, 256], torch.float32, [256, 1], 'x'), _make_tensor([2, 384], torch.int64, [384, 1], 'edge_index'), _make_tensor([384], torch.float32, [1], 'edge_weight'), _make_tensor([384, 64], torch.float32, [64, 1], 'edge_attr')]
