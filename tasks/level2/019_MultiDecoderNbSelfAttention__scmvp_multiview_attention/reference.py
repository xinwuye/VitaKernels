"""VitaKernels: MultiDecoderNbSelfAttention (scmvp_multiview_attention).

Adapted for standalone evaluation with the VitaKernels input contract.
See THIRD_PARTY.md for sources, modifications and applicable notices.
"""

import collections


import torch


import torch.nn as nn


import torch.nn.functional as F


def one_hot(index, n_cat):
    if index is None:
        raise ValueError("category index is required when n_cat > 1")
    if index.ndim == 2 and index.size(1) == n_cat:
        return index.to(dtype=torch.float32)
    if index.ndim == 2 and index.size(1) == 1:
        index = index.squeeze(1)
    return F.one_hot(index.long(), n_cat).to(dtype=torch.float32)


class FCLayers(nn.Module):
    def __init__(
        self,
        n_in,
        n_out,
        n_cat_list=None,
        n_layers=1,
        n_hidden=128,
        dropout_rate=0.0,
        use_batch_norm=True,
        use_relu=True,
        bias=True,
        RNA_mode=True,
    ):
        super().__init__()
        layers_dim = [n_in] + (n_layers - 1) * [n_hidden] + [n_out]
        self.n_cat_list = [n_cat if n_cat > 1 else 0 for n_cat in n_cat_list] if n_cat_list is not None else []
        blocks = []
        for i, (in_dim, out_dim) in enumerate(zip(layers_dim[:-1], layers_dim[1:])):
            modules = [
                nn.Linear(in_dim + sum(self.n_cat_list), out_dim, bias=bias),
                nn.LayerNorm(out_dim, eps=0.0001),
                nn.LeakyReLU() if RNA_mode else None,
                nn.BatchNorm1d(out_dim, momentum=0.01, eps=0.0001) if use_batch_norm else None,
                nn.LeakyReLU() if use_relu else nn.ReLU(),
                nn.Dropout(p=dropout_rate) if dropout_rate > 0 else None,
            ]
            blocks.append((f"Layer {i}", nn.Sequential(*[m for m in modules if m is not None])))
        self.fc_layers = nn.Sequential(collections.OrderedDict(blocks))

    def forward(self, x, *cat_list):
        one_hot_cat_list = []
        if len(self.n_cat_list) > len(cat_list):
            raise ValueError("categorical args provided do not match FCLayers configuration")
        for n_cat, cat in zip(self.n_cat_list, cat_list):
            if n_cat > 1:
                one_hot_cat_list.append(one_hot(cat, n_cat).to(device=x.device, dtype=x.dtype))
        for layers in self.fc_layers:
            for layer in layers:
                if isinstance(layer, nn.BatchNorm1d) and x.dim() == 3:
                    x = torch.cat([(layer(slice_x)).unsqueeze(0) for slice_x in x], dim=0)
                    continue
                if isinstance(layer, nn.Linear):
                    cats = one_hot_cat_list
                    if x.dim() == 3:
                        cats = [o.unsqueeze(0).expand((x.size(0), o.size(0), o.size(1))) for o in one_hot_cat_list]
                    if cats:
                        x = torch.cat((x, *cats), dim=-1)
                x = layer(x)
        return x


class MultiDecoderNbSelfAttention(nn.Module):
    def __init__(self, n_input, rna_output, atac_output, n_cat_list=None, n_layers=1, n_hidden=128, is_cluster=True, n_cluster=5, n_heads=8):
        super().__init__()
        self.n_heads = n_heads
        self.scRNA_decoder = FCLayers(n_input, n_hidden, n_cat_list=n_cat_list, n_layers=n_layers, n_hidden=n_hidden, dropout_rate=0.0, RNA_mode=False)
        self.rna_scale_decoder = nn.Sequential(nn.Linear(n_hidden, 2 * n_hidden), nn.Linear(2 * n_hidden, rna_output), nn.Softmax(dim=-1))
        self.rna_r_decoder = nn.Linear(n_hidden, rna_output)
        self.rna_dropout_decoder = nn.Linear(n_hidden, rna_output)
        self.px_rna_decoder_aux = nn.Sequential(nn.Linear(n_input, n_hidden), nn.Linear(n_hidden, rna_output), nn.Sigmoid())
        self.scATAC_decoder = FCLayers(n_input, n_hidden, n_cat_list=n_cat_list, n_layers=n_layers, n_hidden=n_hidden, dropout_rate=0.0, RNA_mode=False)
        self.cluster_decoder = FCLayers(n_cluster, n_hidden, n_cat_list=n_cat_list, n_layers=n_layers, n_hidden=n_hidden, dropout_rate=0.0)
        self.atac_scale_decoder = nn.Sequential(nn.Linear(n_hidden, n_hidden * 4), nn.Linear(n_hidden * 4, atac_output), nn.Sigmoid())
        self.w_q = nn.Linear(n_hidden, n_hidden)
        self.w_k = nn.Linear(n_hidden, n_hidden)
        self.w_v = nn.Linear(n_hidden, n_hidden)
        self.do = nn.Dropout(0.0)
        self.px_atac_decoder_aux = nn.Sequential(nn.Linear(n_input, n_hidden), nn.Linear(n_hidden, atac_output), nn.Softmax(dim=-1))
        self.atac_r_decoder = nn.Linear(n_hidden, atac_output)
        self.atac_dropout_decoder = nn.Linear(n_hidden, atac_output)
        self.libaray_decoder = FCLayers(n_input, n_hidden, n_cat_list=n_cat_list, n_layers=n_layers, n_hidden=n_hidden, dropout_rate=0.0)
        self.libaray_rna_scale_decoder = nn.Linear(n_hidden, 1)
        self.libaray_atac_scale_decoder = nn.Linear(n_hidden, 1)

    def forward(self, z, z_c, *cat_list, libary_scale, gamma, libary_atac):
        cluster_temp = self.cluster_decoder(gamma, *cat_list)
        p_rna = self.scRNA_decoder(z, *cat_list)
        libaray_temp = self.libaray_decoder(z_c, *cat_list)
        p_rna_scale = self.rna_scale_decoder(p_rna * torch.sigmoid(cluster_temp))
        p_rna_dropout = self.rna_dropout_decoder(p_rna * torch.sigmoid(cluster_temp))
        p_rna_rate = torch.exp(libary_scale) * p_rna_scale * self.px_rna_decoder_aux(z)
        p_rna_r = self.rna_r_decoder(p_rna * torch.sigmoid(cluster_temp))

        p_atac = self.scATAC_decoder(z, *cat_list)
        if p_atac.shape[1] % self.n_heads != 0:
            raise ValueError("n_hidden must be divisible by n_heads")
        Q = self.w_q(p_atac).view(p_atac.shape[0], self.n_heads, p_atac.shape[1] // self.n_heads, -1)
        K = self.w_k(p_atac).view(p_atac.shape[0], self.n_heads, p_atac.shape[1] // self.n_heads, -1)
        V = self.w_v(p_atac).view(p_atac.shape[0], self.n_heads, p_atac.shape[1] // self.n_heads, -1)
        attention = self.do(torch.softmax(torch.matmul(Q, K.permute(0, 1, 3, 2)), dim=-1))
        p_atac = torch.matmul(attention, V).view(p_atac.shape[0], p_atac.shape[1])
        p_atac_scale = self.atac_scale_decoder(p_atac * torch.sigmoid(cluster_temp))
        p_atac_r = self.atac_r_decoder(p_atac * torch.sigmoid(cluster_temp))
        p_atac_dropout = self.atac_dropout_decoder(p_atac * torch.sigmoid(cluster_temp))
        p_atac_scale = p_atac_scale * self.px_atac_decoder_aux(z)
        p_atac_mean = torch.exp(libary_atac) * p_atac_scale
        return p_rna_scale, p_rna_r, p_rna_rate, p_rna_dropout, p_atac_scale, p_atac_r, p_atac_mean, p_atac_dropout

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

class Model(MultiDecoderNbSelfAttention):
    def __init__(self, n_input, rna_output, atac_output, n_cat_list, n_layers, n_hidden, is_cluster, n_cluster, n_heads):
        super().__init__(n_input=n_input, rna_output=rna_output, atac_output=atac_output, n_cat_list=n_cat_list, n_layers=n_layers, n_hidden=n_hidden, is_cluster=is_cluster, n_cluster=n_cluster, n_heads=n_heads)
    def forward(self, z, z_c, input_2, gamma, libary_atac, libary_scale):
        return super().forward(z, z_c, input_2, gamma=gamma, libary_atac=libary_atac, libary_scale=libary_scale)


def get_init_inputs():
    return [20, 128, 256, [0], 1, 128, True, 5, 8]


def get_inputs():
    return [_make_tensor([4, 20], torch.float32, [20, 1], 'z'), _make_tensor([4, 20], torch.float32, [20, 1], 'z_c'), _make_tensor([4, 1], torch.int64, [1, 1], 'input_2'), _make_tensor([4, 5], torch.float32, [5, 1], 'gamma'), _make_tensor([4, 1], torch.float32, [1, 1], 'libary_atac'), _make_tensor([4, 1], torch.float32, [1, 1], 'libary_scale')]
