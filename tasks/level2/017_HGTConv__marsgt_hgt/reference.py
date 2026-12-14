"""VitaKernels: HGTConv (marsgt_hgt).

Tensor-only implementation of the pyHGT computation for this task ABI.
Modified for dense aggregation and deterministic benchmark initialization.
See THIRD_PARTY.md for sources, modifications and applicable notices.
"""
# Copyright (c) 2019 acbull (MIT); see LICENSES/pyhgt.txt.

import math
import torch
from torch import nn
from torch.nn import functional as F


class HGTConv(nn.Module):
    def __init__(self, in_dim, out_dim, num_types, num_relations, n_heads, dropout=0.0, use_norm=True):
        super().__init__()
        if out_dim % n_heads:
            raise ValueError("out_dim must be divisible by n_heads")
        self.in_dim, self.out_dim = in_dim, out_dim
        self.num_types, self.num_relations = num_types, num_relations
        self.n_heads, self.d_k = n_heads, out_dim // n_heads
        self.sqrt_dk = math.sqrt(self.d_k)
        self.use_norm = use_norm

        # The registration order is part of seeded initialization and the state dict.
        for name in ("k_linears", "q_linears", "v_linears", "a_linears"):
            width = out_dim if name == "a_linears" else in_dim
            setattr(self, name, nn.ModuleList(nn.Linear(width, out_dim) for _ in range(num_types)))
        self.norms = nn.ModuleList(nn.LayerNorm(out_dim) for _ in range(num_types if use_norm else 0))
        shape = (num_relations, n_heads, self.d_k, self.d_k)
        self.relation_pri = nn.Parameter(torch.ones(shape[:2]))
        self.relation_att = nn.Parameter(torch.empty(shape))
        self.relation_msg = nn.Parameter(torch.empty(shape))
        self.skip = nn.Parameter(torch.ones(num_types))
        self.drop = nn.Dropout(dropout)
        for parameter in (self.relation_att, self.relation_msg):
            nn.init.xavier_uniform_(parameter)

    def _project(self, sender, receiver, relation, x, y):
        def heads(linear, features):
            return linear(features).reshape(-1, self.n_heads, self.d_k)

        query = heads(self.q_linears[receiver], y)
        key = heads(self.k_linears[sender], x)
        value = heads(self.v_linears[sender], x)
        key = torch.einsum("ehd,hdf->ehf", key, self.relation_att[relation])
        score = (query * key).sum(-1) * self.relation_pri[relation] / self.sqrt_dk
        message = torch.einsum("ehd,hdf->ehf", value, self.relation_msg[relation])
        return score, message

    def forward(self, node_inp, node_type, edge_index, edge_type):
        source, target = edge_index.unbind()
        source_types, target_types = node_type[source], node_type[target]
        send, receive = node_inp[source], node_inp[target]
        n = node_inp.size(0)
        e = source.size(0)
        scores = node_inp.new_zeros((e, self.n_heads))
        vectors = node_inp.new_zeros((e, self.n_heads, self.d_k))

        for s in range(self.num_types):
            starts = source_types == s
            for t in range(self.num_types):
                endpoints = starts & (target_types == t)
                for r in range(self.num_relations):
                    edges = endpoints & (edge_type == r)
                    if edges.any():
                        scores[edges], vectors[edges] = self._project(s, t, r, send[edges], receive[edges])

        # Softmax is per destination and head, across all incoming relations.
        weights = torch.zeros_like(scores)
        for vertex in range(n):
            incoming = target == vertex
            if incoming.any():
                weights[incoming] = scores[incoming].softmax(dim=0)
        weighted = (vectors * weights.unsqueeze(-1)).reshape(e, self.out_dim)
        incidence = F.one_hot(target, num_classes=n).to(weighted)
        aggregated = F.gelu(incidence.mT @ weighted)

        result = torch.zeros_like(aggregated)
        for kind, projection in enumerate(self.a_linears):
            selection = node_type == kind
            if selection.any():
                transformed = self.drop(projection(aggregated[selection]))
                mix = self.skip[kind].sigmoid()
                residual = transformed * mix + node_inp[selection] * (1.0 - mix)
                result[selection] = self.norms[kind](residual) if self.use_norm else residual
        return result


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

class Model(HGTConv):
    def __init__(self, in_dim, out_dim, num_types, num_relations, n_heads, dropout, use_norm):
        super().__init__(in_dim=in_dim, out_dim=out_dim, num_types=num_types, num_relations=num_relations, n_heads=n_heads, dropout=dropout, use_norm=use_norm)
    def forward(self, node_inp, node_type, edge_index, edge_type):
        return super().forward(node_inp, node_type, edge_index, edge_type)


def get_init_inputs():
    return [64, 64, 3, 2, 4, 0.0, True]


def get_inputs():
    return [_make_tensor([36, 64], torch.float32, [64, 1], 'node_inp'), _make_tensor([36], torch.int64, [1], 'node_type'), _make_tensor([2, 448], torch.int64, [448, 1], 'edge_index'), _make_tensor([448], torch.int64, [1], 'edge_type')]
