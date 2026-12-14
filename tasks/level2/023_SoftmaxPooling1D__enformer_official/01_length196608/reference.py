"""VitaKernels: SoftmaxPooling1D (01_length196608).

Adapted for standalone evaluation with the VitaKernels input contract.
See THIRD_PARTY.md for sources, modifications and applicable notices.
"""

import torch


import torch.nn as nn


import torch.nn.functional as F


class SoftmaxPooling1D(nn.Module):
    def __init__(self, channels, pool_size=2, w_init_scale=2.0):
        super().__init__()
        self.pool_size = pool_size
        self.logit_linear = nn.Linear(channels, channels, bias=False)
        nn.init.eye_(self.logit_linear.weight)
        with torch.no_grad():
            self.logit_linear.weight.mul_(w_init_scale)

    def forward(self, x):
        batch_size, channels, length = x.shape
        if length % self.pool_size != 0:
            raise ValueError("Enformer softmax pooling requires length divisible by pool_size")
        x = x.transpose(1, 2).reshape(batch_size, length // self.pool_size, self.pool_size, channels)
        weights = F.softmax(self.logit_linear(x), dim=2)
        return torch.sum(x * weights, dim=2).transpose(1, 2).contiguous()


class Model(SoftmaxPooling1D):
    def __init__(self, channels, pool_size, w_init_scale):
        super().__init__(channels=channels, pool_size=pool_size, w_init_scale=w_init_scale)
    def forward(self, x):
        return super().forward(x)


"""Enformer and IsoFormer invocations at length 196608."""

import torch


def get_init_inputs():
    return [768, 2, 2.0]


def get_inputs():
    return [torch.randn(1, 768, 196608)]
