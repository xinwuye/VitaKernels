"""VitaKernels: NBDataDecoder (glue_scglue_default).

Adapted for standalone evaluation with the VitaKernels input contract.
See THIRD_PARTY.md for sources, modifications and applicable notices.
"""

import torch


import torch.nn as nn


import torch.nn.functional as F


EPS = 1e-7


class NBDataDecoder(nn.Module):
    def __init__(self, out_features, n_batches=1):
        super().__init__()
        self.scale_lin = nn.Parameter(torch.zeros(n_batches, out_features))
        self.bias = nn.Parameter(torch.zeros(n_batches, out_features))
        self.log_theta = nn.Parameter(torch.zeros(n_batches, out_features))

    def forward(self, u, v, batch, l):
        scale = F.softplus(self.scale_lin[batch])
        logit_mu = scale * (u @ v.t()) + self.bias[batch]
        mu = F.softmax(logit_mu, dim=1) * l.clamp_min(EPS)
        log_theta = self.log_theta[batch]
        logits = (mu + EPS).log() - log_theta
        return logits, log_theta.exp()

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

class Model(NBDataDecoder):
    def __init__(self, out_features, n_batches):
        super().__init__(out_features=out_features, n_batches=n_batches)
        with torch.no_grad():
            self.scale_lin.uniform_(-0.5, 0.5)
            self.bias.uniform_(-0.25, 0.25)
            self.log_theta.uniform_(-0.75, 0.75)

    def forward(self, u, v, batch, l):
        return super().forward(u, v, batch, l)


def get_init_inputs():
    return [32, 1]


def get_inputs():
    return [_make_tensor([4, 50], torch.float32, [50, 1], 'u'), _make_tensor([32, 50], torch.float32, [50, 1], 'v'), _make_tensor([4], torch.int64, [1], 'batch'), _make_tensor([4, 1], torch.float32, [1, 1], 'l')]
