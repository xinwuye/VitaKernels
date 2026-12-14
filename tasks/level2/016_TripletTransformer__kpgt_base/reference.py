"""VitaKernels: TripletTransformer (kpgt_base).

Adapted for standalone evaluation with the VitaKernels input contract.
See THIRD_PARTY.md for sources, modifications and applicable notices.
"""

import torch


import torch.nn as nn


import torch.nn.functional as F


def segment_sum(messages, dst, num_nodes):
    one_hot = F.one_hot(dst, num_classes=num_nodes).to(messages.dtype).transpose(0, 1)
    return one_hot @ messages


def edge_softmax_by_dst(logits, dst, num_nodes):
    edge_count, num_heads = logits.shape
    edge_ids = torch.arange(edge_count, device=logits.device)
    mask = F.one_hot(dst, num_classes=num_nodes).to(torch.bool).transpose(0, 1)
    grouped = logits.unsqueeze(0).expand(num_nodes, edge_count, num_heads)
    grouped = grouped.masked_fill(~mask.unsqueeze(-1), torch.finfo(logits.dtype).min)
    weights_by_dst = torch.softmax(grouped, dim=1)
    return weights_by_dst[dst, edge_ids]


class MLP(nn.Module):
    def __init__(self, d_in_feats, d_out_feats, n_dense_layers, activation, d_hidden_feats=None):
        super().__init__()
        if n_dense_layers < 2:
            raise ValueError("KPGT MLP expects at least two dense layers")
        self.d_hidden_feats = d_out_feats if d_hidden_feats is None else d_hidden_feats
        self.in_proj = nn.Linear(d_in_feats, self.d_hidden_feats)
        self.dense_layer_list = nn.ModuleList(
            [nn.Linear(self.d_hidden_feats, self.d_hidden_feats) for _ in range(n_dense_layers - 2)]
        )
        self.out_proj = nn.Linear(self.d_hidden_feats, d_out_feats)
        self.act = activation

    def forward(self, feats):
        feats = self.act(self.in_proj(feats))
        for layer in self.dense_layer_list:
            feats = self.act(layer(feats))
        return self.out_proj(feats)


class Residual(nn.Module):
    def __init__(self, d_in_feats, d_out_feats, n_ffn_dense_layers, feat_drop, activation):
        super().__init__()
        self.norm = nn.LayerNorm(d_in_feats)
        self.in_proj = nn.Linear(d_in_feats, d_out_feats)
        self.ffn = MLP(d_out_feats, d_out_feats, n_ffn_dense_layers, activation, d_hidden_feats=d_out_feats * 4)
        self.feat_dropout = nn.Dropout(feat_drop)

    def forward(self, x, y):
        x = x + self.feat_dropout(self.in_proj(y))
        y = self.norm(x)
        y = self.ffn(y)
        y = self.feat_dropout(y)
        return x + y


class TripletTransformer(nn.Module):
    def __init__(
        self,
        d_feats,
        d_hpath_ratio,
        path_length,
        n_heads,
        n_ffn_dense_layers,
        feat_drop=0.0,
        attn_drop=0.0,
        activation=nn.GELU(),
    ):
        super().__init__()
        if d_feats % n_heads != 0:
            raise ValueError("d_feats must be divisible by n_heads")
        self.d_feats = d_feats
        self.d_trip_path = d_feats // d_hpath_ratio
        self.path_length = path_length
        self.n_heads = n_heads
        self.scale = d_feats ** (-0.5)
        self.attention_norm = nn.LayerNorm(d_feats)
        self.qkv = nn.Linear(d_feats, d_feats * 3)
        self.node_out_layer = Residual(d_feats, d_feats, n_ffn_dense_layers, feat_drop, activation)
        self.attn_dropout = nn.Dropout(p=attn_drop)

    def forward(self, num_nodes, edge_index, triplet_h, dist_attn, path_attn):
        src, dst = edge_index
        new_triplet_h = self.attention_norm(triplet_h)
        qkv = self.qkv(new_triplet_h).reshape(-1, 3, self.n_heads, self.d_feats // self.n_heads)
        qkv = qkv.permute(1, 0, 2, 3)
        q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]

        node_attn = (q[src] * k[dst]).sum(dim=-1)
        logits = node_attn + dist_attn + path_attn
        weights = self.attn_dropout(edge_softmax_by_dst(logits, dst, num_nodes))
        messages = (v[src] * weights.unsqueeze(-1)).reshape(edge_index.shape[1], self.d_feats)
        aggregated = segment_sum(messages, dst, num_nodes)
        return self.node_out_layer(triplet_h, aggregated)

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

class Model(TripletTransformer):
    def __init__(self, d_feats, d_hpath_ratio, path_length, n_heads, n_ffn_dense_layers, feat_drop, attn_drop, activation):
        super().__init__(d_feats=d_feats, d_hpath_ratio=d_hpath_ratio, path_length=path_length, n_heads=n_heads, n_ffn_dense_layers=n_ffn_dense_layers, feat_drop=feat_drop, attn_drop=attn_drop, activation=activation)
    def forward(self, num_nodes, edge_index, triplet_h, dist_attn, path_attn):
        return super().forward(num_nodes, edge_index, triplet_h, dist_attn, path_attn)


def get_init_inputs():
    return [768, 12, 5, 12, 2, 0.0, 0.0, torch.nn.GELU(approximate='none')]


def get_inputs():
    return [18, _make_tensor([2, 68], torch.int64, [68, 1], 'edge_index'), _make_tensor([18, 768], torch.float32, [768, 1], 'triplet_h'), _make_tensor([68, 12], torch.float32, [12, 1], 'dist_attn'), _make_tensor([68, 12], torch.float32, [12, 1], 'path_attn')]
