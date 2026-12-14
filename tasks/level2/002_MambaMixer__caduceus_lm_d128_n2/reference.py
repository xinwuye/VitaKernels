"""VitaKernels: MambaMixer (caduceus_lm_d128_n2).

Adapted for standalone evaluation with the VitaKernels input contract.
See THIRD_PARTY.md for sources, modifications and applicable notices.
"""
# Copyright (c) 2023, Tri Dao, Albert Gu.

import math


import torch


import torch.nn as nn


import torch.nn.functional as F


class MambaMixer(nn.Module):
    def __init__(
        self,
        d_model,
        d_state,
        d_conv,
        expand,
        dt_rank,
        dt_min,
        dt_max,
        dt_init_floor,
        conv_bias,
        bias,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.d_inner = int(expand * d_model)
        self.dt_rank = math.ceil(d_model / 16) if dt_rank == "auto" else dt_rank
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=bias)
        self.conv1d = nn.Conv1d(
            self.d_inner,
            self.d_inner,
            kernel_size=d_conv,
            groups=self.d_inner,
            padding=d_conv - 1,
            bias=conv_bias,
        )
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)
        self.A_log = nn.Parameter(torch.log(torch.arange(1, d_state + 1, dtype=torch.float32)).repeat(self.d_inner, 1))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=bias)
        self._init_dt(dt_min, dt_max, dt_init_floor)

    def _init_dt(self, dt_min, dt_max, dt_init_floor):
        dt = torch.exp(torch.rand(self.d_inner) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min))
        dt = torch.clamp(dt, min=dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_dt)

    def forward(self, hidden_states):
        batch_size, seq_len, _ = hidden_states.shape
        xz = self.in_proj(hidden_states)
        x, z = xz.chunk(2, dim=-1)
        x = x.transpose(1, 2)
        x = self.conv1d(x)[:, :, :seq_len]
        x = F.silu(x)

        x_proj = self.x_proj(x.transpose(1, 2).reshape(batch_size * seq_len, self.d_inner))
        dt, b_state, c_state = torch.split(x_proj, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = self.dt_proj(dt).view(batch_size, seq_len, self.d_inner).transpose(1, 2)
        b_state = b_state.view(batch_size, seq_len, self.d_state)
        c_state = c_state.view(batch_size, seq_len, self.d_state)

        a = -torch.exp(self.A_log.float()).to(dtype=x.dtype, device=x.device)
        d = self.D.to(dtype=x.dtype, device=x.device)
        state = x.new_zeros(batch_size, self.d_inner, self.d_state)
        outputs = []
        z = z.to(dtype=x.dtype)
        for t in range(seq_len):
            delta = F.softplus(dt[:, :, t])
            a_bar = torch.exp(delta.unsqueeze(-1) * a.unsqueeze(0))
            b_bar = delta.unsqueeze(-1) * b_state[:, t, :].unsqueeze(1)
            state = state * a_bar + b_bar * x[:, :, t].unsqueeze(-1)
            y_t = (state * c_state[:, t, :].unsqueeze(1)).sum(dim=-1) + d * x[:, :, t]
            y_t = y_t * F.silu(z[:, t, :])
            outputs.append(y_t)
        y = torch.stack(outputs, dim=1)
        return self.out_proj(y)


batch_size = 2


seq_len = 256


d_model = 128


d_state = 16


d_conv = 4


expand = 2


dt_rank = "auto"


dt_min = 0.001


dt_max = 0.1


dt_init_floor = 1e-4


conv_bias = True


bias = False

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

class Model(MambaMixer):
    def __init__(self, d_model, d_state, d_conv, expand, dt_rank, dt_min, dt_max, dt_init_floor, conv_bias, bias):
        super().__init__(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand, dt_rank=dt_rank, dt_min=dt_min, dt_max=dt_max, dt_init_floor=dt_init_floor, conv_bias=conv_bias, bias=bias)
    def forward(self, hidden_states):
        return super().forward(hidden_states)


def get_init_inputs():
    return [128, 16, 4, 2, 'auto', 0.001, 0.1, 0.0001, True, False]


def get_inputs():
    return [_make_tensor([2, 256, 128], torch.float32, [32768, 128, 1], 'hidden_states')]
