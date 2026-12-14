"""VitaKernels: MultiheadAttention (enformer_official).

Adapted for standalone evaluation with the VitaKernels input contract.
See THIRD_PARTY.md for sources, modifications and applicable notices.
"""

import math


import torch


import torch.nn as nn


import torch.nn.functional as F


def relative_shift(x):
    to_pad = torch.zeros_like(x[..., :1])
    x = torch.cat([to_pad, x], dim=-1)
    batch_size, num_heads, t1, t2 = x.shape
    x = x.reshape(batch_size, num_heads, t2, t1)
    x = x[:, :, 1:, :]
    x = x.reshape(batch_size, num_heads, t1, t2 - 1)
    return x[:, :, :, : (t2 + 1) // 2]


def _prepend_dims(x, positions_ndim):
    return x.reshape([1] * positions_ndim + list(x.shape))


def positional_features_exponential(positions, feature_size, seq_length, min_half_life=3.0):
    max_range = math.log(float(seq_length)) / math.log(2.0)
    half_life = torch.pow(
        torch.tensor(2.0, device=positions.device, dtype=positions.dtype),
        torch.linspace(min_half_life, max_range, feature_size, device=positions.device, dtype=positions.dtype),
    )
    half_life = _prepend_dims(half_life, positions.dim())
    return torch.exp(-math.log(2.0) / half_life * positions.abs().unsqueeze(-1))


def positional_features_central_mask(positions, feature_size, seq_length):
    del seq_length
    center_widths = torch.pow(
        torch.tensor(2.0, device=positions.device, dtype=positions.dtype),
        torch.arange(1, feature_size + 1, device=positions.device, dtype=positions.dtype),
    ) - 1
    center_widths = _prepend_dims(center_widths, positions.dim())
    return (center_widths > positions.abs().unsqueeze(-1)).to(positions.dtype)


def gamma_pdf(x, concentration, rate):
    log_unnormalized_prob = torch.xlogy(concentration - 1.0, x) - rate * x
    log_normalization = torch.lgamma(concentration) - concentration * torch.log(rate)
    return torch.exp(log_unnormalized_prob - log_normalization)


def positional_features_gamma(positions, feature_size, seq_length):
    stddev = seq_length / (2 * feature_size)
    start_mean = seq_length / feature_size
    mean = torch.linspace(start_mean, seq_length, feature_size, device=positions.device, dtype=positions.dtype)
    mean = _prepend_dims(mean, positions.dim())
    concentration = (mean / stddev) ** 2
    rate = mean / stddev**2
    probs = gamma_pdf(positions.abs().unsqueeze(-1), concentration, rate) + 1e-8
    return probs / torch.amax(probs, dim=-1, keepdim=True)


def positional_features_all(positions, feature_size, seq_length):
    num_components = 6
    if feature_size % num_components != 0:
        raise ValueError("feature_size must be divisible by six for Enformer relative features")
    num_basis = feature_size // num_components
    embeddings = torch.cat(
        [
            positional_features_exponential(positions, num_basis, seq_length),
            positional_features_central_mask(positions, num_basis, seq_length),
            positional_features_gamma(positions, num_basis, seq_length),
        ],
        dim=-1,
    )
    return torch.cat([embeddings, torch.sign(positions).unsqueeze(-1) * embeddings], dim=-1)


def _sonnet_variance_scaling_linear_(weight):
    """Match Sonnet VarianceScaling(scale=2.0) for a Linear weight."""
    fan_in = weight.shape[1]
    target_std = math.sqrt(2.0 / max(1, fan_in))
    distribution_stddev = 0.87962566103423978
    std = target_std / distribution_stddev
    nn.init.trunc_normal_(weight, mean=0.0, std=std, a=-2.0 * std, b=2.0 * std)


class MultiheadAttention(nn.Module):
    def __init__(self, channels, num_heads):
        super().__init__()
        if channels % num_heads != 0:
            raise ValueError("channels must be divisible by num_heads")
        self.num_heads = num_heads
        self.value_size = channels // num_heads
        self.key_size = 64
        self.num_relative_position_features = channels // num_heads
        key_proj_size = self.key_size * num_heads
        embedding_size = self.value_size * num_heads
        self.q_layer = nn.Linear(channels, key_proj_size, bias=False)
        self.k_layer = nn.Linear(channels, key_proj_size, bias=False)
        self.v_layer = nn.Linear(channels, embedding_size, bias=False)
        self.embedding_layer = nn.Linear(embedding_size, embedding_size)
        _sonnet_variance_scaling_linear_(self.embedding_layer.weight)
        nn.init.zeros_(self.embedding_layer.bias)
        self.r_k_layer = nn.Linear(self.num_relative_position_features, key_proj_size, bias=False)
        self.r_w_bias = nn.Parameter(torch.empty(1, num_heads, 1, self.key_size))
        self.r_r_bias = nn.Parameter(torch.empty(1, num_heads, 1, self.key_size))
        nn.init.kaiming_normal_(self.r_w_bias)
        nn.init.kaiming_normal_(self.r_r_bias)

    def _multihead_output(self, linear, inputs):
        output = linear(inputs)
        num_channels = output.shape[-1] // self.num_heads
        return output.view(output.shape[0], output.shape[1], self.num_heads, num_channels).transpose(1, 2)

    def forward(self, inputs):
        batch_size, seq_len, _ = inputs.shape
        q = self._multihead_output(self.q_layer, inputs)
        k = self._multihead_output(self.k_layer, inputs)
        v = self._multihead_output(self.v_layer, inputs)
        q = q * (self.key_size**-0.5)
        distances = torch.arange(-seq_len + 1, seq_len, dtype=inputs.dtype, device=inputs.device).unsqueeze(0)
        positional_encodings = positional_features_all(
            distances,
            feature_size=self.num_relative_position_features,
            seq_length=seq_len,
        )
        r_k = self._multihead_output(self.r_k_layer, positional_encodings)
        content_logits = torch.matmul(q + self.r_w_bias, k.transpose(-1, -2))
        relative_logits = torch.matmul(q + self.r_r_bias, r_k.transpose(-1, -2))
        logits = content_logits + relative_shift(relative_logits)
        weights = F.softmax(logits, dim=-1)
        output = torch.matmul(weights, v)
        output = output.transpose(1, 2).contiguous().view(batch_size, seq_len, -1)
        return self.embedding_layer(output)


batch_size = 1


channels = 1536


num_heads = 8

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

class Model(MultiheadAttention):
    def __init__(self, channels, num_heads):
        super().__init__(channels=channels, num_heads=num_heads)
    def forward(self, inputs):
        return super().forward(inputs)


def get_init_inputs():
    return [1536, 8]


def get_inputs():
    return [_make_tensor([1, 1536, 1536], torch.float32, [2359296, 1536, 1], 'inputs')]
