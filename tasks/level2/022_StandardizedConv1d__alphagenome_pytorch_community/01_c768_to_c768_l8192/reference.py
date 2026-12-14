"""VitaKernels: StandardizedConv1d (01_c768_to_c768_l8192).

Adapted for standalone evaluation with the VitaKernels input contract.
See THIRD_PARTY.md for sources, modifications and applicable notices.
"""

import torch


import torch.nn as nn


import torch.nn.functional as F


class StandardizedConv1d(nn.Conv1d):
    """1D Convolution with weight standardization and learned scaling.

    Expects NCL format (B, C, S).
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding='same', dilation=1, groups=1, bias=True):
        super().__init__(in_channels, out_channels, kernel_size, stride, padding=0, dilation=dilation, groups=groups, bias=bias)
        # JAX uses padding='SAME'. PyTorch 'same' padding requires specific setup or manual padding.
        # We will handle padding in forward to match 'SAME' behavior roughly.
        self.pad_mode = padding

        # Scale parameter
        self.scale = nn.Parameter(torch.ones(out_channels, 1, 1))

    def forward(self, x):
        # x: (B, C, S) - NCL format

        # Weight standardization
        # JAX: w -= mean(w, axis=(0, 1)) -> (kernel_width, input_channels)
        # PyTorch weight: (out_channels, in_channels, kernel_width)
        # We want to standardize over (in_channels, kernel_width) corresponding to fan-in?
        # JAX shape: (width, input_channels, output_channels). Mean axis (0, 1) means mean over width and input_channels.
        # PyTorch equivalent: mean over (1, 2).

        w = self.weight
        mean = w.mean(dim=(1, 2), keepdim=True)
        var = w.var(dim=(1, 2), keepdim=True, unbiased=False)

        fan_in = self.in_channels * self.kernel_size[0]
        scale_factor = torch.rsqrt(torch.maximum(var * fan_in, torch.tensor(1e-4, device=w.device, dtype=w.dtype))) * self.scale

        w_standardized = (w - mean) * scale_factor

        # Padding 'SAME' manually if needed, or use functional
        # For even kernel sizes, 'same' padding is asymmetric. JAX/TF usually pad more on the right.
        if self.pad_mode == 'same':
            # Padding formulation:
            # Note: this formula is valid for stride=1 only (the only stride used in this model).
            pad_total = self.kernel_size[0] - 1
            pad_left = pad_total // 2
            pad_right = pad_total - pad_left
            x = F.pad(x, (pad_left, pad_right))

        return F.conv1d(x, w_standardized, self.bias, self.stride, 0, self.dilation, self.groups)

class Model(StandardizedConv1d):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias):
        super().__init__(in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)
    def forward(self, x):
        return super().forward(x)


"""AlphaGenome decoder invocation."""

import torch


def get_init_inputs():
    return [768, 768, 5, 1, "same", 1, 1, True]


def get_inputs():
    return [torch.randn(1, 768, 8192)]
