"""VitaKernels: TransformerConv (01_in512_out64).

Adapted for standalone evaluation with the VitaKernels input contract.
See THIRD_PARTY.md for sources, modifications and applicable notices.
"""

import math


import torch


import torch.nn as nn


import torch.nn.functional as F


def edge_softmax_by_dst(scores, dst, num_nodes):
    weights = torch.zeros_like(scores)
    for node in range(num_nodes):
        idx = dst == node
        if bool(idx.any()):
            weights[idx] = torch.softmax(scores[idx], dim=0)
    return weights


class TransformerConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.lin_key = nn.Linear(in_channels, out_channels)
        self.lin_query = nn.Linear(in_channels, out_channels)
        self.lin_value = nn.Linear(in_channels, out_channels)
        self.lin_skip = nn.Linear(in_channels, out_channels)

    def forward(self, x, edge_index):
        src, dst = edge_index[0], edge_index[1]
        key = self.lin_key(x)
        query = self.lin_query(x)
        value = self.lin_value(x)
        scores = (query[dst] * key[src]).sum(dim=-1) / math.sqrt(self.out_channels)
        alpha = edge_softmax_by_dst(scores, dst, x.size(0)).unsqueeze(-1)
        messages = alpha * value[src]
        one_hot_dst = F.one_hot(dst, num_classes=x.size(0)).to(dtype=x.dtype)
        out = one_hot_dst.t().matmul(messages)
        return out + self.lin_skip(x)


class Model(TransformerConv):
    def __init__(self, in_channels, out_channels):
        super().__init__(in_channels=in_channels, out_channels=out_channels)
    def forward(self, x, edge_index):
        return super().forward(x, edge_index)


"""SiGra c4 invocation."""

import torch


def get_init_inputs():
    return [512, 64]


def get_inputs():
    num_nodes, num_edges = 24, 144
    src = torch.arange(num_edges, dtype=torch.long) % num_nodes
    dst = (src + torch.arange(num_edges, dtype=torch.long) // num_nodes + 1) % num_nodes
    return [torch.randn(num_nodes, 512), torch.stack((src, dst))]
