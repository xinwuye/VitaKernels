"""VitaKernels: BANLayer (drugban_vanilla).

Adapted for standalone evaluation with the VitaKernels input contract.
See THIRD_PARTY.md for sources, modifications and applicable notices.
"""

import torch


import torch.nn as nn


from torch.nn.utils.weight_norm import weight_norm


class FCNet(nn.Module):
    def __init__(self, dims, act="ReLU", dropout=0.0):
        super().__init__()
        layers = []
        for i in range(len(dims) - 2):
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            layers.append(weight_norm(nn.Linear(dims[i], dims[i + 1]), dim=None))
            if act:
                layers.append(getattr(nn, act)())
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        layers.append(weight_norm(nn.Linear(dims[-2], dims[-1]), dim=None))
        if act:
            layers.append(getattr(nn, act)())
        self.main = nn.Sequential(*layers)

    def forward(self, x):
        return self.main(x)


class BANLayer(nn.Module):
    def __init__(self, v_dim, q_dim, h_dim, h_out, act="ReLU", dropout=0.0, k=3):
        super().__init__()
        self.c = 32
        self.k = k
        self.h_dim = h_dim
        self.h_out = h_out
        self.v_net = FCNet([v_dim, h_dim * self.k], act=act, dropout=dropout)
        self.q_net = FCNet([q_dim, h_dim * self.k], act=act, dropout=dropout)
        if k > 1:
            self.p_net = nn.AvgPool1d(self.k, stride=self.k)
        if h_out <= self.c:
            self.h_mat = nn.Parameter(torch.Tensor(1, h_out, 1, h_dim * self.k).normal_())
            self.h_bias = nn.Parameter(torch.Tensor(1, h_out, 1, 1).normal_())
        else:
            self.h_net = weight_norm(nn.Linear(h_dim * self.k, h_out), dim=None)
        self.bn = nn.BatchNorm1d(h_dim)

    def attention_pooling(self, v, q, att_map):
        fusion_logits = torch.einsum("bvk,bvq,bqk->bk", (v, att_map, q))
        if self.k > 1:
            fusion_logits = self.p_net(fusion_logits.unsqueeze(1)).squeeze(1) * self.k
        return fusion_logits

    def forward(self, v, q):
        v_num = v.size(1)
        q_num = q.size(1)
        v_ = self.v_net(v)
        q_ = self.q_net(q)
        att_maps = torch.einsum("xhyk,bvk,bqk->bhvq", (self.h_mat, v_, q_)) + self.h_bias
        logits = self.attention_pooling(v_, q_, att_maps[:, 0, :, :])
        for i in range(1, self.h_out):
            logits = logits + self.attention_pooling(v_, q_, att_maps[:, i, :, :])
        logits = self.bn(logits)
        return logits, att_maps.view(-1, self.h_out, v_num, q_num)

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

class Model(BANLayer):
    def __init__(self, v_dim, q_dim, h_dim, h_out, act, dropout, k):
        super().__init__(v_dim=v_dim, q_dim=q_dim, h_dim=h_dim, h_out=h_out, act=act, dropout=dropout, k=k)
    def forward(self, v, q):
        return super().forward(v, q)


def get_init_inputs():
    return [128, 128, 256, 2, 'ReLU', 0.0, 3]


def get_inputs():
    return [_make_tensor([2, 290, 128], torch.float32, [37120, 128, 1], 'v'), _make_tensor([2, 1185, 128], torch.float32, [151680, 128, 1], 'q')]
