"""VitaKernels: DataEncoder (02_atac_without_nb_normalization).

Adapted for standalone evaluation with the VitaKernels input contract.
See THIRD_PARTY.md for sources, modifications and applicable notices.
"""

import torch.nn as nn


import torch.nn.functional as F


EPS = 1e-7


class DataEncoder(nn.Module):
    def __init__(self, in_features, out_features, h_depth=2, h_dim=256, dropout=0.0, nb_normalize=False):
        super().__init__()
        self.h_depth = h_depth
        self.nb_normalize = nb_normalize
        layers = []
        ptr_dim = in_features
        for _ in range(h_depth):
            layers.append(nn.Linear(ptr_dim, h_dim))
            layers.append(nn.LeakyReLU(negative_slope=0.2))
            layers.append(nn.BatchNorm1d(h_dim))
            layers.append(nn.Dropout(dropout))
            ptr_dim = h_dim
        self.layers = nn.ModuleList(layers)
        self.loc = nn.Linear(ptr_dim, out_features)
        self.std_lin = nn.Linear(ptr_dim, out_features)

    def compute_l(self, x):
        if not self.nb_normalize:
            return None
        return x.sum(dim=1, keepdim=True)

    def normalize(self, x, l):
        if not self.nb_normalize:
            return x
        return (x * (1e4 / l.clamp_min(EPS))).log1p()

    def forward(self, x, xrep=None):
        l = self.compute_l(x)
        ptr = xrep if xrep is not None and xrep.numel() else self.normalize(x, l)
        for layer in self.layers:
            ptr = layer(ptr)
        loc = self.loc(ptr)
        std = F.softplus(self.std_lin(ptr)) + EPS
        return loc, std, l

class Model(DataEncoder):
    def __init__(self, in_features, out_features, h_depth, h_dim, dropout, nb_normalize):
        super().__init__(in_features=in_features, out_features=out_features, h_depth=h_depth, h_dim=h_dim, dropout=dropout, nb_normalize=nb_normalize)
    def forward(self, x, xrep=None):
        return super().forward(x, xrep=xrep)


"""SCGLUE ATAC encoder invocation."""

import torch


def get_init_inputs():
    return [24, 50, 2, 256, 0.0, False]


def get_inputs():
    counts = torch.poisson(torch.full((4, 24), 2.0))
    return [counts, None]
