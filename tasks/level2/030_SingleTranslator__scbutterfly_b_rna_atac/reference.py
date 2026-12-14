"""VitaKernels: SingleTranslator (scbutterfly_b_rna_atac).

Adapted for standalone evaluation with the VitaKernels input contract.
See THIRD_PARTY.md for sources, modifications and applicable notices.
"""

import torch.nn as nn


class SingleTranslator(nn.Module):
    def __init__(self, translator_input_dim, translator_embed_dim, translator_embed_act_list):
        super().__init__()
        mean_activation, log_var_activation, decoder_activation = translator_embed_act_list
        self.encoder_l_mu = nn.Linear(translator_input_dim, translator_embed_dim)
        self.encoder_l_d = nn.Linear(translator_input_dim, translator_embed_dim)
        self.decoder_l = nn.Linear(translator_embed_dim, translator_input_dim)
        for module in [self.encoder_l_mu, self.encoder_l_d, self.decoder_l]:
            nn.init.xavier_uniform_(module.weight)
        self.encoder_bn_mu = nn.BatchNorm1d(translator_embed_dim)
        self.encoder_bn_d = nn.BatchNorm1d(translator_embed_dim)
        self.decoder_bn = nn.BatchNorm1d(translator_input_dim)
        self.encoder_act_mu = mean_activation
        self.encoder_act_d = log_var_activation
        self.decoder_act = decoder_activation

    def forward(self, x):
        mu = self.encoder_act_mu(self.encoder_bn_mu(self.encoder_l_mu(x)))
        logvar = self.encoder_act_d(self.encoder_bn_d(self.encoder_l_d(x)))
        out = self.decoder_act(self.decoder_bn(self.decoder_l(mu)))
        return out, mu, logvar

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

class Model(SingleTranslator):
    def __init__(self, translator_input_dim, translator_embed_dim, translator_embed_act_list):
        super().__init__(translator_input_dim=translator_input_dim, translator_embed_dim=translator_embed_dim, translator_embed_act_list=translator_embed_act_list)
    def forward(self, x):
        return super().forward(x)


def get_init_inputs():
    return [128, 128, [torch.nn.LeakyReLU(negative_slope=0.01), torch.nn.LeakyReLU(negative_slope=0.01), torch.nn.LeakyReLU(negative_slope=0.01)]]


def get_inputs():
    return [_make_tensor([4, 128], torch.float32, [128, 1], 'x')]
