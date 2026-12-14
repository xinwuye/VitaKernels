"""VitaKernels: GINConv (molebert_gin_graphpred).

Tensor-only implementation of the pretrain-gnns computation for this task ABI.
Modified for dense aggregation and deterministic benchmark initialization.
See THIRD_PARTY.md for sources, modifications and applicable notices.
"""
# Copyright (c) 2020 snap-stanford (MIT); see LICENSES/pretrain_gnns.txt.

import torch
from torch import nn


NUM_BOND_TYPE = 6
NUM_BOND_DIRECTION = 3


class GINConv(nn.Module):
    def __init__(self, emb_dim, out_dim):
        super().__init__()
        hidden = emb_dim * 2
        self.mlp = nn.Sequential(nn.Linear(emb_dim, hidden), nn.ReLU(), nn.Linear(hidden, out_dim))
        self.edge_embedding1 = nn.Embedding(NUM_BOND_TYPE, emb_dim)
        self.edge_embedding2 = nn.Embedding(NUM_BOND_DIRECTION, emb_dim)
        for table in (self.edge_embedding1, self.edge_embedding2):
            nn.init.xavier_uniform_(table.weight)

    def forward(self, x, edge_index, edge_attr):
        if edge_index.ndim != 2 or edge_index.size(0) != 2:
            raise ValueError(f"edge_index must have shape [2, E], got {tuple(edge_index.shape)}")

        # Append one (bond=4, direction=0) edge per vertex, in vertex order.
        size = x.size(0)
        self_ids = torch.arange(size, device=edge_index.device, dtype=torch.long)
        senders, receivers = torch.cat((edge_index, self_ids.expand(2, -1)), dim=1).unbind()
        loops = edge_attr.new_zeros((size, 2))
        loops[:, 0] = 4
        bonds, directions = torch.cat((edge_attr, loops)).unbind(dim=1)
        offsets = self.edge_embedding1(bonds) + self.edge_embedding2(directions)

        # Keep the benchmark's dense reduction, including parallel edges.
        contributions = x[senders] + offsets
        incidence = nn.functional.one_hot(receivers, size).to(contributions)
        pooled = incidence.mT @ contributions
        return self.mlp(pooled)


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

class Model(GINConv):
    def __init__(self, emb_dim, out_dim):
        super().__init__(emb_dim=emb_dim, out_dim=out_dim)
    def forward(self, x, edge_index, edge_attr):
        return super().forward(x, edge_index, edge_attr)


def get_init_inputs():
    return [300, 300]


def get_inputs():
    return [_make_tensor([64, 300], torch.float32, [300, 1], 'x'), _make_tensor([2, 128], torch.int64, [128, 1], 'edge_index'), _make_tensor([128, 2], torch.int64, [2, 1], 'edge_attr')]
