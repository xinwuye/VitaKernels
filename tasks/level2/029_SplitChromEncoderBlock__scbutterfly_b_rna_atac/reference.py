"""VitaKernels: SplitChromEncoderBlock (scbutterfly_b_rna_atac).

Adapted for standalone evaluation with the VitaKernels input contract.
See THIRD_PARTY.md for sources, modifications and applicable notices.
"""

import torch


import torch.nn as nn


class SplitChromEncoderBlock(nn.Module):
    def __init__(self, nlayer, dim_list, act_list, chrom_list, dropout_rate, noise_rate):
        super().__init__()
        if sum(chrom_list) != dim_list[0]:
            raise ValueError("sum(chrom_list) must equal ATAC input dimension")
        self.nlayer = nlayer
        self.chrom_list = chrom_list
        self.noise_dropout = nn.Dropout(noise_rate)
        self.linear_list = nn.ModuleList()
        self.bn_list = nn.ModuleList()
        self.activation_list = nn.ModuleList()
        self.dropout_list = nn.ModuleList()
        for i in range(nlayer):
            if i == 0:
                first_linear = nn.ModuleList()
                first_bn = nn.ModuleList()
                first_act = nn.ModuleList()
                first_dropout = nn.ModuleList()
                out_per_chrom = dim_list[i + 1] // len(chrom_list)
                for chrom_dim in chrom_list:
                    linear = nn.Linear(chrom_dim, out_per_chrom)
                    nn.init.xavier_uniform_(linear.weight)
                    first_linear.append(linear)
                    first_bn.append(nn.BatchNorm1d(out_per_chrom))
                    first_act.append(act_list[i])
                    first_dropout.append(nn.Dropout(dropout_rate))
                self.linear_list.append(first_linear)
                self.bn_list.append(first_bn)
                self.activation_list.append(first_act)
                self.dropout_list.append(first_dropout)
            else:
                linear = nn.Linear(dim_list[i], dim_list[i + 1])
                nn.init.xavier_uniform_(linear.weight)
                self.linear_list.append(linear)
                self.bn_list.append(nn.BatchNorm1d(dim_list[i + 1]))
                self.activation_list.append(act_list[i])
                if i != nlayer - 1:
                    self.dropout_list.append(nn.Dropout(dropout_rate))

    def forward(self, x):
        x = self.noise_dropout(x)
        for i in range(self.nlayer):
            if i == 0:
                splits = torch.split(x, self.chrom_list, dim=1)
                parts = []
                for j, split in enumerate(splits):
                    part = self.linear_list[0][j](split)
                    part = self.bn_list[0][j](part)
                    part = self.activation_list[0][j](part)
                    part = self.dropout_list[0][j](part)
                    parts.append(part)
                x = torch.cat(parts, dim=1)
            else:
                x = self.activation_list[i](self.bn_list[i](self.linear_list[i](x)))
                if i != self.nlayer - 1:
                    x = self.dropout_list[i](x)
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

class Model(SplitChromEncoderBlock):
    def __init__(self, nlayer, dim_list, act_list, chrom_list, dropout_rate, noise_rate):
        super().__init__(nlayer=nlayer, dim_list=dim_list, act_list=act_list, chrom_list=chrom_list, dropout_rate=dropout_rate, noise_rate=noise_rate)
    def forward(self, x):
        return super().forward(x)


def get_init_inputs():
    return [2, [256, 128, 128], [torch.nn.LeakyReLU(negative_slope=0.01), torch.nn.LeakyReLU(negative_slope=0.01)], [64, 64, 64, 64], 0.0, 0.0]


def get_inputs():
    return [_make_tensor([4, 256], torch.float32, [256, 1], 'x')]
