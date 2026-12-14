"""VitaKernels: EncLayer (proteinmpnn_v_48_020).

Adapted for standalone evaluation with the VitaKernels input contract.
See THIRD_PARTY.md for sources, modifications and applicable notices.
"""

import torch


import torch.nn as nn


def gather_nodes(nodes, neighbor_idx):
    neighbors_flat = neighbor_idx.reshape((neighbor_idx.shape[0], -1))
    neighbors_flat = neighbors_flat.unsqueeze(-1).expand(-1, -1, nodes.size(2))
    neighbor_features = torch.gather(nodes, 1, neighbors_flat)
    return neighbor_features.reshape(list(neighbor_idx.shape)[:3] + [-1])


def cat_neighbors_nodes(h_nodes, h_neighbors, e_idx):
    h_nodes = gather_nodes(h_nodes, e_idx)
    return torch.cat([h_neighbors, h_nodes], -1)


class PositionWiseFeedForward(nn.Module):
    def __init__(self, num_hidden, num_ff):
        super().__init__()
        self.W_in = nn.Linear(num_hidden, num_ff)
        self.W_out = nn.Linear(num_ff, num_hidden)
        self.act = nn.GELU()

    def forward(self, h_v):
        return self.W_out(self.act(self.W_in(h_v)))


class EncLayer(nn.Module):
    def __init__(self, num_hidden, num_in, dropout=0.0, scale=30):
        super().__init__()
        self.scale = scale
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(num_hidden)
        self.norm2 = nn.LayerNorm(num_hidden)
        self.norm3 = nn.LayerNorm(num_hidden)
        self.W1 = nn.Linear(num_hidden + num_in, num_hidden)
        self.W2 = nn.Linear(num_hidden, num_hidden)
        self.W3 = nn.Linear(num_hidden, num_hidden)
        self.W11 = nn.Linear(num_hidden + num_in, num_hidden)
        self.W12 = nn.Linear(num_hidden, num_hidden)
        self.W13 = nn.Linear(num_hidden, num_hidden)
        self.act = nn.GELU()
        self.dense = PositionWiseFeedForward(num_hidden, num_hidden * 4)

    def forward(self, h_v, h_e, e_idx, mask_v=None, mask_attend=None):
        h_ev = cat_neighbors_nodes(h_v, h_e, e_idx)
        h_v_expand = h_v.unsqueeze(-2).expand(-1, -1, h_ev.size(-2), -1)
        h_ev = torch.cat([h_v_expand, h_ev], -1)
        h_message = self.W3(self.act(self.W2(self.act(self.W1(h_ev)))))
        if mask_attend is not None:
            h_message = mask_attend.unsqueeze(-1) * h_message
        dh = torch.sum(h_message, -2) / self.scale
        h_v = self.norm1(h_v + self.dropout1(dh))

        dh = self.dense(h_v)
        h_v = self.norm2(h_v + self.dropout2(dh))
        if mask_v is not None:
            h_v = mask_v.unsqueeze(-1) * h_v

        h_ev = cat_neighbors_nodes(h_v, h_e, e_idx)
        h_v_expand = h_v.unsqueeze(-2).expand(-1, -1, h_ev.size(-2), -1)
        h_ev = torch.cat([h_v_expand, h_ev], -1)
        h_message = self.W13(self.act(self.W12(self.act(self.W11(h_ev)))))
        h_e = self.norm3(h_e + self.dropout3(h_message))
        return h_v, h_e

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

class Model(EncLayer):
    def __init__(self, num_hidden, num_in, dropout, scale):
        super().__init__(num_hidden=num_hidden, num_in=num_in, dropout=dropout, scale=scale)
    def forward(self, h_v, h_e, e_idx, mask_v, mask_attend):
        return super().forward(h_v, h_e, e_idx, mask_v, mask_attend)


def get_init_inputs():
    return [128, 256, 0.0, 30]


def get_inputs():
    return [_make_tensor([1, 96, 128], torch.float32, [12288, 128, 1], 'h_v'), _make_tensor([1, 96, 48, 128], torch.float32, [589824, 6144, 128, 1], 'h_e'), _make_tensor([1, 96, 48], torch.int64, [4608, 48, 1], 'e_idx'), _make_tensor([1, 96], torch.float32, [96, 1], 'mask_v'), _make_tensor([1, 96, 48], torch.float32, [4608, 48, 1], 'mask_attend')]
