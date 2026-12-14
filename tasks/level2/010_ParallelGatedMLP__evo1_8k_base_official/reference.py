"""VitaKernels: ParallelGatedMLP (evo1_8k_base_official).

Adapted for standalone evaluation with the VitaKernels input contract.
See THIRD_PARTY.md for sources, modifications and applicable notices.
"""
# Copyright (c) Together (StripedHyena).

import torch.nn as nn


import torch.nn.functional as F


def grab_first_if_tuple(x):
    if x.__class__.__name__ == "tuple":
        return x[0]
    else:
        return x


class ParallelGatedMLP(nn.Module):
    def __init__(
        self,
        config,
    ):
        super().__init__()

        multiple_of = config.get("inner_size_multiple_of", 64)
        self.act_type = config.get("mlp_activation", "silu")
        if self.act_type == "gelu":
            self.act = F.gelu
        elif self.act_type == "silu":
            self.act = F.silu
        else:
            raise NotImplementedError

        self.multiple_of = multiple_of * config.model_parallel_size

        inner_size = int(2 * config.hidden_size * 4 / 3)
        inner_size = self.multiple_of * ((inner_size + self.multiple_of - 1) // self.multiple_of)
        if config.get("inner_mlp_size", None) is not None:
            inner_size = config.inner_mlp_size

        self.l1 = nn.Linear(
            in_features=config.hidden_size,
            out_features=inner_size,
            bias=False,
        )
        self.l2 = nn.Linear(
            in_features=config.hidden_size,
            out_features=inner_size,
            bias=False,
        )
        self.l3 = nn.Linear(
            in_features=inner_size,
            out_features=config.hidden_size,
            bias=False,
        )

    def forward(self, z):
        z1, z2 = self.l1(z), self.l2(z)
        z1, z2 = grab_first_if_tuple(z1), grab_first_if_tuple(z2)
        y = self.l3(self.act(z1) * z2)
        return grab_first_if_tuple(y)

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

class Model(ParallelGatedMLP):
    def __init__(self, config):
        super().__init__(config=config)
        _state_dtypes = {'l1.weight': torch.bfloat16, 'l2.weight': torch.bfloat16, 'l3.weight': torch.bfloat16}
        for name, parameter in self.named_parameters():
            if name in _state_dtypes:
                parameter.data = parameter.data.to(_state_dtypes[name])
        for name, buffer in self.named_buffers():
            if name in _state_dtypes:
                buffer.data = buffer.data.to(_state_dtypes[name])
    def forward(self, z):
        return super().forward(z)


def get_init_inputs():
    return [_Config({'attn_layer_idxs': [8, 16, 24], 'column_split': True, 'eps': 1e-06, 'final_norm': True, 'hidden_size': 4096, 'hyena_filter_groups': 1, 'hyena_layer_idxs': [0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 17, 18, 19, 20, 21, 22, 23, 25, 26, 27, 28, 29, 30, 31], 'inference_mode': True, 'inner_mlp_size': None, 'inner_size_multiple_of': 16, 'log_intermediate_values': False, 'make_vocab_size_divisible_by': 8, 'max_sequence_len': 8192, 'mha_out_proj_bias': True, 'mlp_activation': 'gelu', 'mlp_init_method': 'torch.nn.init.zeros_', 'mlp_output_init_method': 'torch.nn.init.zeros_', 'model_parallel_size': 1, 'num_attention_heads': 32, 'num_filters': 4096, 'num_layers': 32, 'pile_parallel_size': 1, 'prefill_style': 'fft', 'proj_groups': 1, 'qkv_proj_bias': True, 'rng_fork': False, 'short_filter_bias': True, 'short_filter_length': 3, 'smeared_gqa': False, 'split_k0': True, 'state_size': 8, 'tie_embeddings': True, 'tokenizer_type': 'CharLevelTokenizer', 'use_flash_attn': True, 'use_flash_depthwise': False, 'use_flash_rmsnorm': False, 'use_flashfft': False, 'vocab_size': 512})]


def get_inputs():
    return [_make_tensor([1, 256, 4096], torch.bfloat16, [1048576, 4096, 1], 'z')]
