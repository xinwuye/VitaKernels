"""VitaKernels: HyenaOperator (hyenadna_tiny_1k_d256).

Adapted for standalone evaluation with the VitaKernels input contract.
See THIRD_PARTY.md for sources, modifications and applicable notices.
"""

import math


import torch


import torch.nn as nn


def fftconv(u, k, bias):
    seq_len = u.shape[-1]
    fft_size = 2 * seq_len
    k_f = torch.fft.rfft(k, n=fft_size) / fft_size
    u_f = torch.fft.rfft(u.to(dtype=k.dtype), n=fft_size)
    y = torch.fft.irfft(u_f * k_f, n=fft_size, norm="forward")[..., :seq_len]
    return (y + u * bias.unsqueeze(-1)).to(dtype=u.dtype)


class OptimModule(nn.Module):
    def register(self, name, tensor, lr=None, wd=0.0):
        if lr == 0.0:
            self.register_buffer(name, tensor)
        else:
            self.register_parameter(name, nn.Parameter(tensor))
            optim = {}
            if lr is not None:
                optim["lr"] = lr
            if wd is not None:
                optim["weight_decay"] = wd
            setattr(getattr(self, name), "_optim", optim)


class Sin(nn.Module):
    def __init__(self, dim, w=10, train_freq=True):
        super().__init__()
        freq = w * torch.ones(1, dim)
        self.freq = nn.Parameter(freq) if train_freq else freq

    def forward(self, x):
        return torch.sin(self.freq * x)


class PositionalEmbedding(OptimModule):
    def __init__(self, emb_dim, seq_len, lr_pos_emb=0.0):
        super().__init__()
        if emb_dim % 2 == 0 or emb_dim < 3:
            raise ValueError("Hyena positional embedding dimension must be odd and at least 3")
        self.seq_len = seq_len
        t = torch.linspace(0, 1, seq_len)[None, :, None]
        bands = (emb_dim - 1) // 2
        t_rescaled = torch.linspace(0, seq_len - 1, seq_len)[None, :, None]
        w = 2 * math.pi * t_rescaled / seq_len
        f = torch.linspace(1e-4, bands - 1, bands)[None, None]
        z = torch.exp(-1j * f * w)
        z = torch.cat([t, z.real, z.imag], dim=-1)
        self.register("z", z, lr=lr_pos_emb)
        self.register("t", t, lr=0.0)

    def forward(self, length):
        if length > self.seq_len:
            raise ValueError(f"requested filter length {length} exceeds configured length {self.seq_len}")
        return self.z[:, :length], self.t[:, :length]


class ExponentialModulation(OptimModule):
    def __init__(
        self,
        d_model,
        fast_decay_pct=0.3,
        slow_decay_pct=1.5,
        target=1e-2,
        modulation_lr=0.0,
        modulate=True,
        shift=0.05,
    ):
        super().__init__()
        self.modulate = modulate
        self.shift = shift
        max_decay = math.log(target) / fast_decay_pct
        min_decay = math.log(target) / slow_decay_pct
        deltas = torch.linspace(min_decay, max_decay, d_model)[None, None]
        self.register("deltas", deltas, lr=modulation_lr)

    def forward(self, t, x):
        if self.modulate:
            decay = torch.exp(-t * self.deltas.abs())
            x = x * (decay + self.shift)
        return x


class HyenaFilter(OptimModule):
    def __init__(
        self,
        d_model,
        emb_dim=5,
        order=64,
        seq_len=1026,
        lr=6e-4,
        lr_pos_emb=0.0,
        dropout=0.0,
        w=10,
        wd=0.0,
        bias=True,
        num_inner_mlps=2,
        modulate=True,
    ):
        super().__init__()
        if not bias:
            raise ValueError("The selected HyenaDNA config uses filter bias")
        self.d_model = d_model
        self.bias = nn.Parameter(torch.randn(self.d_model))
        self.dropout = nn.Dropout(dropout)
        act = Sin(dim=order, w=w)
        self.pos_emb = PositionalEmbedding(emb_dim, seq_len, lr_pos_emb)
        layers = [nn.Linear(emb_dim, order), act]
        for _ in range(num_inner_mlps):
            layers.append(nn.Linear(order, order))
            layers.append(act)
        layers.append(nn.Linear(order, d_model, bias=False))
        self.implicit_filter = nn.Sequential(*layers)
        self.modulation = ExponentialModulation(d_model, modulate=modulate)
        for child in self.implicit_filter.children():
            for name in child.state_dict():
                parameter = getattr(child, name)
                setattr(parameter, "_optim", {"weight_decay": wd, "lr": lr})

    def filter(self, length):
        z, t = self.pos_emb(length)
        h = self.implicit_filter(z)
        return self.modulation(t, h)

    def forward(self, x, length, k=None, bias=None):
        if k is None:
            k = self.filter(length)
        if isinstance(k, tuple):
            k = k[0]
        if bias is None:
            bias = self.bias
        return fftconv(x, k, bias)


class HyenaOperator(nn.Module):
    def __init__(
        self,
        d_model,
        l_max,
        order=2,
        filter_order=64,
        dropout=0.0,
        filter_dropout=0.0,
        emb_dim=5,
        local_order=3,
        modulate=True,
        w=10,
        lr=6e-4,
        wd=0.0,
        lr_pos_emb=0.0,
    ):
        super().__init__()
        if local_order != 3:
            raise ValueError("This task implements the official local_order=3 HyenaDNA config")
        self.d_model = d_model
        self.l_max = l_max
        self.order = order
        inner_width = d_model * (order + 1)
        self.dropout = nn.Dropout(dropout)
        self.in_proj = nn.Linear(d_model, inner_width)
        self.out_proj = nn.Linear(d_model, d_model)
        self.short_filter = nn.Conv1d(inner_width, inner_width, 3, padding=2, groups=inner_width)
        self.filter_fn = HyenaFilter(
            d_model * (order - 1),
            emb_dim=emb_dim,
            order=filter_order,
            seq_len=l_max,
            lr=lr,
            lr_pos_emb=lr_pos_emb,
            dropout=filter_dropout,
            w=w,
            wd=wd,
            modulate=modulate,
        )

    def forward(self, u):
        length = u.size(-2)
        if length > self.l_max:
            raise ValueError(f"sequence length {length} exceeds l_max {self.l_max}")
        u = self.in_proj(u).transpose(1, 2)
        uc = self.short_filter(u)[..., :length]
        chunks = torch.split(uc, self.d_model, dim=1)
        x_chunks = chunks[:-1]
        v = chunks[-1]

        k = self.filter_fn.filter(length)
        k = k.reshape(length, self.order - 1, self.d_model).permute(1, 2, 0)
        bias = self.filter_fn.bias.reshape(self.order - 1, self.d_model)
        for order_idx, x_i in enumerate(reversed(x_chunks[1:])):
            v = self.dropout(v * x_i)
            v = self.filter_fn(v, length, k=k[order_idx], bias=bias[order_idx])
        y = (v * x_chunks[0]).transpose(1, 2)
        return self.out_proj(y)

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

class Model(HyenaOperator):
    def __init__(self, d_model, l_max, order, filter_order, dropout, filter_dropout, emb_dim, local_order, modulate, w, lr, wd, lr_pos_emb):
        super().__init__(d_model=d_model, l_max=l_max, order=order, filter_order=filter_order, dropout=dropout, filter_dropout=filter_dropout, emb_dim=emb_dim, local_order=local_order, modulate=modulate, w=w, lr=lr, wd=wd, lr_pos_emb=lr_pos_emb)
    def forward(self, u):
        return super().forward(u)


def get_init_inputs():
    return [256, 1026, 2, 64, 0.0, 0.0, 5, 3, True, 10, 0.0006, 0.0, 0.0]


def get_inputs():
    return [_make_tensor([2, 256, 256], torch.float32, [65536, 256, 1], 'u')]
