"""VitaKernels: GCNConv (scprotein_stage2_gcn).

Adapted for standalone evaluation with the VitaKernels input contract.
See THIRD_PARTY.md for sources, modifications and applicable notices.
"""

import torch


import torch.nn as nn


import torch.nn.functional as F


def add_self_loops(edge_index, num_nodes):
    loop = torch.arange(num_nodes, device=edge_index.device, dtype=torch.long)
    loop = torch.stack((loop, loop), dim=0)
    return torch.cat((edge_index, loop), dim=1)


def segment_sum_by_index(values, index, num_segments):
    selector = F.one_hot(index, num_classes=num_segments).to(dtype=values.dtype, device=values.device)
    return selector.transpose(0, 1).matmul(values)


class GCNConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.lin = nn.Linear(in_channels, out_channels, bias=False)
        self.bias = nn.Parameter(torch.zeros(out_channels))

    def forward(self, x, edge_index):
        if edge_index.dtype != torch.long or edge_index.shape[0] != 2:
            raise ValueError("edge_index must be int64 with shape [2, E]")
        num_nodes = x.size(0)
        edge_index = add_self_loops(edge_index, num_nodes)
        row, col = edge_index[0], edge_index[1]
        edge_weight = x.new_ones(row.numel())
        deg = F.one_hot(col, num_classes=num_nodes).to(dtype=x.dtype, device=x.device).sum(dim=0)
        deg_inv_sqrt = deg.clamp(min=1).pow(-0.5)
        norm = deg_inv_sqrt[row] * edge_weight * deg_inv_sqrt[col]
        x = self.lin(x)
        out = segment_sum_by_index(x[row] * norm[:, None], col, num_nodes)
        return out + self.bias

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

class Model(GCNConv):
    def __init__(self, in_channels, out_channels):
        super().__init__(in_channels=in_channels, out_channels=out_channels)
    def forward(self, x, edge_index):
        return super().forward(x, edge_index)


def get_init_inputs():
    return [3042, 800]


def get_inputs():
    return [_make_tensor([256, 3042], torch.float32, [3042, 1], 'x'), _make_tensor([2, 1024], torch.int64, [1024, 1], 'edge_index')]
