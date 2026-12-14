"""VitaKernels: DihedralFeatures (rhodesign_ss_official).

Adapted for standalone evaluation with the VitaKernels input contract.
See THIRD_PARTY.md for sources, modifications and applicable notices.
"""

import torch


import torch.nn as nn


class Normalize(nn.Module):
    def __init__(self, features, epsilon=1e-6):
        super(Normalize, self).__init__()
        self.gain = nn.Parameter(torch.ones(features))
        self.bias = nn.Parameter(torch.zeros(features))
        self.epsilon = epsilon

    def forward(self, x, dim=-1):
        mu = x.mean(dim, keepdim=True)
        sigma = torch.sqrt(x.var(dim, keepdim=True) + self.epsilon)
        gain = self.gain
        bias = self.bias
        # Reshape
        if dim != -1:
            shape = [1] * len(mu.size())
            shape[dim] = self.gain.size()[0]
            gain = gain.view(shape)
            bias = bias.view(shape)
        return gain * (x - mu) / (sigma + self.epsilon) + bias


class DihedralFeatures(nn.Module):
    def __init__(self, node_embed_dim):
        """ Embed dihedral angle features. """
        super(DihedralFeatures, self).__init__()
        # 4 dihedral angles; sin and cos of each angle
        node_in = 6
        # Normalization and embedding
        self.node_embedding = nn.Linear(node_in,  node_embed_dim, bias=True)
        self.norm_nodes = Normalize(node_embed_dim)

    def forward(self, X):
        """ Featurize coordinates as an attributed graph """
        V = self.rna_dihedrals(X)
        V = self.node_embedding(V)
        V = self.norm_nodes(V)
        return V

    @staticmethod
    def _cal(cord_tns):
        """Calculate dihedral angles in the batch mode.

        Args:
        * cord_tns: 3D coordinates of size B * N x 4 x 3

        Returns:
        * rad_vec: dihedral angles (in radian, ranging from -pi to pi) of size N
        """
        eps = 1e-6
        x1, x2, x3, x4 = [torch.squeeze(x, dim=2) for x in torch.split(cord_tns, 1, dim=2)]
        a1 = x2 - x1
        a2 = x3 - x2
        a3 = x4 - x3
        v1 = torch.cross(a1, a2, dim=2)
        v1 = v1 / (torch.norm(v1, dim=2, keepdim=True) + eps)  # is this necessary?
        v2 = torch.cross(a2, a3, dim=2)
        v2 = v2 / (torch.norm(v2, dim=2, keepdim=True) + eps)  # is this necessary?
        sign = torch.sign(torch.sum(v1 * a3, dim=2))
        sign[sign == 0.0] = 1.0  # to avoid multiplication with zero
        rad_vec = sign * torch.arccos(torch.clip(
            torch.sum(v1 * v2, dim=2) / (torch.norm(v1, dim=2) * torch.norm(v2, dim=2) + eps), -1.0, 1.0))

        return rad_vec

    def rna_dihedrals(self, X):
        """
        args:
            X: (B * L * 8 * 3) adjunct coordinates for rna dihedral angel computation
                it is composed of atoms (C4', C1', N1, C2, C5', O5, O5', P)
        returns:
            D_features: B *  L * 8
        """

        # computate angles (-pi,pi)
        n1 = self._cal(X[:,:,[0,1,2,3],:]).unsqueeze(-1) # C4' C1' N1 C2 -> B * L * 1
        n2 = self._cal(X[:,:,[2,1,0,4],:]).unsqueeze(-1) # N1 C1' C4' C5'
        # n3 = self._cal(X[:,:,[1,0,4,5],:]).unsqueeze(-1) # C1' C4' C5' O5
        n4 = self._cal(X[:,:,[0,4,5,6],:]).unsqueeze(-1) # C4' C5' O5' P

        D = torch.cat((n1,n2,n4),dim=-1) # B*L*3
        D_features = torch.cat((torch.cos(D), torch.sin(D)), 2)

        return D_features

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

class Model(DihedralFeatures):
    def __init__(self, node_embed_dim):
        super().__init__(node_embed_dim=node_embed_dim)
    def forward(self, X):
        return super().forward(X)


def get_init_inputs():
    return [512]


def get_inputs():
    return [_make_tensor([1, 16, 8, 3], torch.float32, [384, 24, 3, 1], 'X')]
