"""VitaKernels: ProteinFeatures (proteinmpnn_v_48_020).

Adapted for standalone evaluation with the VitaKernels input contract.
See THIRD_PARTY.md for sources, modifications and applicable notices.
"""

import torch


import torch.nn as nn


import torch.nn.functional as F


def gather_edges(edges, neighbor_idx):
    neighbors = neighbor_idx.unsqueeze(-1).expand(-1, -1, -1, edges.size(-1))
    return torch.gather(edges, 2, neighbors)


class PositionalEncodings(nn.Module):
    def __init__(self, num_embeddings, max_relative_feature=32):
        super().__init__()
        self.max_relative_feature = max_relative_feature
        self.linear = nn.Linear(2 * max_relative_feature + 2, num_embeddings)

    def forward(self, offset, mask):
        clipped = torch.clamp(offset + self.max_relative_feature, 0, 2 * self.max_relative_feature)
        d = clipped * mask + (1 - mask) * (2 * self.max_relative_feature + 1)
        d_onehot = F.one_hot(d.long(), 2 * self.max_relative_feature + 2)
        return self.linear(d_onehot.float())


class ProteinFeatures(nn.Module):
    def __init__(
        self,
        edge_features,
        node_features,
        num_positional_embeddings=16,
        num_rbf=16,
        top_k=48,
        augment_eps=0.0,
    ):
        super().__init__()
        if augment_eps != 0.0:
            raise ValueError("This deterministic parent-model configuration requires augment_eps=0.0")
        self.edge_features = edge_features
        self.node_features = node_features
        self.top_k = top_k
        self.augment_eps = augment_eps
        self.num_rbf = num_rbf
        self.embeddings = PositionalEncodings(num_positional_embeddings)
        edge_in = num_positional_embeddings + num_rbf * 25
        self.edge_embedding = nn.Linear(edge_in, edge_features, bias=False)
        self.norm_edges = nn.LayerNorm(edge_features)

    def _dist(self, x, mask, eps=1e-6):
        mask_2d = mask.unsqueeze(1) * mask.unsqueeze(2)
        dx = x.unsqueeze(1) - x.unsqueeze(2)
        distances = mask_2d * torch.sqrt(torch.sum(dx**2, 3) + eps)
        d_max, _ = torch.max(distances, -1, keepdim=True)
        d_adjust = distances + (1.0 - mask_2d) * d_max
        k = min(self.top_k, x.shape[1])
        return torch.topk(d_adjust, k, dim=-1, largest=False)

    def _rbf(self, distances):
        d_min, d_max, d_count = 2.0, 22.0, self.num_rbf
        d_mu = torch.linspace(d_min, d_max, d_count, device=distances.device).view([1, 1, 1, -1])
        d_sigma = (d_max - d_min) / d_count
        d_expand = distances.unsqueeze(-1)
        return torch.exp(-((d_expand - d_mu) / d_sigma) ** 2)

    def _get_rbf(self, atom_a, atom_b, e_idx):
        distances = torch.sqrt(torch.sum((atom_a[:, :, None, :] - atom_b[:, None, :, :]) ** 2, -1) + 1e-6)
        neighbor_distances = gather_edges(distances[:, :, :, None], e_idx)[:, :, :, 0]
        return self._rbf(neighbor_distances)

    def forward(self, x, mask, residue_idx, chain_labels):
        if x.ndim != 4 or x.shape[2:] != (4, 3):
            raise ValueError(f"X must have shape [B, L, 4, 3], got {tuple(x.shape)}")
        b_vec = x[:, :, 1, :] - x[:, :, 0, :]
        c_vec = x[:, :, 2, :] - x[:, :, 1, :]
        a_vec = torch.cross(b_vec, c_vec, dim=-1)
        cb = -0.58273431 * a_vec + 0.56802827 * b_vec - 0.54067466 * c_vec + x[:, :, 1, :]
        ca = x[:, :, 1, :]
        n_atom = x[:, :, 0, :]
        c_atom = x[:, :, 2, :]
        o_atom = x[:, :, 3, :]

        d_neighbors, e_idx = self._dist(ca, mask)
        rbf_all = [
            self._rbf(d_neighbors),
            self._get_rbf(n_atom, n_atom, e_idx),
            self._get_rbf(c_atom, c_atom, e_idx),
            self._get_rbf(o_atom, o_atom, e_idx),
            self._get_rbf(cb, cb, e_idx),
            self._get_rbf(ca, n_atom, e_idx),
            self._get_rbf(ca, c_atom, e_idx),
            self._get_rbf(ca, o_atom, e_idx),
            self._get_rbf(ca, cb, e_idx),
            self._get_rbf(n_atom, c_atom, e_idx),
            self._get_rbf(n_atom, o_atom, e_idx),
            self._get_rbf(n_atom, cb, e_idx),
            self._get_rbf(cb, c_atom, e_idx),
            self._get_rbf(cb, o_atom, e_idx),
            self._get_rbf(o_atom, c_atom, e_idx),
            self._get_rbf(n_atom, ca, e_idx),
            self._get_rbf(c_atom, ca, e_idx),
            self._get_rbf(o_atom, ca, e_idx),
            self._get_rbf(cb, ca, e_idx),
            self._get_rbf(c_atom, n_atom, e_idx),
            self._get_rbf(o_atom, n_atom, e_idx),
            self._get_rbf(cb, n_atom, e_idx),
            self._get_rbf(c_atom, cb, e_idx),
            self._get_rbf(o_atom, cb, e_idx),
            self._get_rbf(c_atom, o_atom, e_idx),
        ]
        rbf_all = torch.cat(tuple(rbf_all), dim=-1)

        offset = residue_idx[:, :, None] - residue_idx[:, None, :]
        offset = gather_edges(offset[:, :, :, None], e_idx)[:, :, :, 0]
        same_chain = ((chain_labels[:, :, None] - chain_labels[:, None, :]) == 0).long()
        e_chains = gather_edges(same_chain[:, :, :, None], e_idx)[:, :, :, 0]
        e_positional = self.embeddings(offset.long(), e_chains)
        e_features = torch.cat((e_positional, rbf_all), -1)
        return self.norm_edges(self.edge_embedding(e_features)), e_idx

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

class Model(ProteinFeatures):
    def __init__(self, edge_features, node_features, num_positional_embeddings, num_rbf, top_k, augment_eps):
        super().__init__(edge_features=edge_features, node_features=node_features, num_positional_embeddings=num_positional_embeddings, num_rbf=num_rbf, top_k=top_k, augment_eps=augment_eps)
    def forward(self, x, mask, residue_idx, chain_labels):
        return super().forward(x, mask, residue_idx, chain_labels)


def get_init_inputs():
    return [128, 128, 16, 16, 48, 0.0]


def get_inputs():
    return [_make_tensor([1, 96, 4, 3], torch.float32, [1152, 12, 3, 1], 'x'), _make_tensor([1, 96], torch.float32, [96, 1], 'mask'), _make_tensor([1, 96], torch.int64, [96, 1], 'residue_idx'), _make_tensor([1, 96], torch.int64, [96, 1], 'chain_labels')]
