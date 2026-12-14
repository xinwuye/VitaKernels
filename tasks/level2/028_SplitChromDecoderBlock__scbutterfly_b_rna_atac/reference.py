"""VitaKernels: SplitChromDecoderBlock (scbutterfly_b_rna_atac).

Adapted for standalone evaluation with the VitaKernels input contract.
See THIRD_PARTY.md for sources, modifications and applicable notices.
"""

import torch


import torch.nn as nn


class SplitChromDecoderBlock(nn.Module):
    def __init__(self, nlayer, dim_list, act_list, chrom_list, dropout_rate, noise_rate):
        super().__init__()
        if sum(chrom_list) != dim_list[-1]:
            raise ValueError("sum(chrom_list) must equal ATAC output dimension")
        self.nlayer = nlayer
        self.chrom_list = chrom_list
        self.noise_dropout = nn.Dropout(noise_rate)
        self.linear_list = nn.ModuleList()
        self.bn_list = nn.ModuleList()
        self.activation_list = nn.ModuleList()
        self.dropout_list = nn.ModuleList()
        for i in range(nlayer):
            if i != nlayer - 1:
                linear = nn.Linear(dim_list[i], dim_list[i + 1])
                nn.init.xavier_uniform_(linear.weight)
                self.linear_list.append(linear)
                self.bn_list.append(nn.BatchNorm1d(dim_list[i + 1]))
                self.activation_list.append(act_list[i])
                self.dropout_list.append(nn.Dropout(dropout_rate))
            else:
                last_linear = nn.ModuleList()
                last_bn = nn.ModuleList()
                last_act = nn.ModuleList()
                in_per_chrom = dim_list[i] // len(chrom_list)
                for chrom_dim in chrom_list:
                    linear = nn.Linear(in_per_chrom, chrom_dim)
                    nn.init.xavier_uniform_(linear.weight)
                    last_linear.append(linear)
                    last_bn.append(nn.BatchNorm1d(chrom_dim))
                    last_act.append(act_list[i])
                self.linear_list.append(last_linear)
                self.bn_list.append(last_bn)
                self.activation_list.append(last_act)

    def forward(self, x):
        x = self.noise_dropout(x)
        for i in range(self.nlayer):
            if i != self.nlayer - 1:
                x = self.activation_list[i](self.bn_list[i](self.linear_list[i](x)))
                x = self.dropout_list[i](x)
            else:
                chunks = torch.chunk(x, len(self.chrom_list), dim=1)
                parts = []
                for j, chunk in enumerate(chunks):
                    part = self.linear_list[i][j](chunk)
                    part = self.bn_list[i][j](part)
                    parts.append(self.activation_list[i][j](part))
                x = torch.cat(parts, dim=1)
        return x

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

class Model(SplitChromDecoderBlock):
    def __init__(self, nlayer, dim_list, act_list, chrom_list, dropout_rate, noise_rate):
        super().__init__(nlayer=nlayer, dim_list=dim_list, act_list=act_list, chrom_list=chrom_list, dropout_rate=dropout_rate, noise_rate=noise_rate)
    def forward(self, x):
        return super().forward(x)


def get_init_inputs():
    return [2, [128, 128, 256], [torch.nn.LeakyReLU(negative_slope=0.01), torch.nn.Sigmoid()], [64, 64, 64, 64], 0.0, 0.0]


def get_inputs():
    return [_make_tensor([4, 128], torch.float32, [128, 1], 'x')]
