"""VitaKernels: GraphDecoder (glue_scglue_default).

Adapted for standalone evaluation with the VitaKernels input contract.
See THIRD_PARTY.md for sources, modifications and applicable notices.
"""

import torch.nn as nn


class GraphDecoder(nn.Module):
    def forward(self, v, edge_index, edge_sign):
        src, dst = edge_index
        return edge_sign * (v[src] * v[dst]).sum(dim=1)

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

class Model(GraphDecoder):
    def __init__(self):
        super().__init__()
    def forward(self, v, edge_index, edge_sign):
        return super().forward(v, edge_index, edge_sign)


def get_init_inputs():
    return []


def get_inputs():
    return [_make_tensor([56, 50], torch.float32, [50, 1], 'v'), _make_tensor([2, 112], torch.int64, [112, 1], 'edge_index'), _make_tensor([112], torch.float32, [1], 'edge_sign')]
