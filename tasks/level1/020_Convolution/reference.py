# VitaKernels operator: 020_Convolution
# Representative model signatures; see THIRD_PARTY.md for source projects.
# V01 source(s): alphagenome_pytorch_community
#     source-resolved parameters: {'api': 'conv1d', 'stride': (1,), 'padding': (0,), 'dilation': (1,), 'groups': 1, 'transposed': False, 'output_padding': (0,), 'bias_present': True}
#     observed backend operator: aten.convolution.default
#     task API: torch.nn.functional.conv1d / conv_transpose1d
#     input:  [1, 1536, 132]:float32/strided stride=[202752, 132, 1]; [1536, 1536, 5]:float32/strided stride=[7680, 5, 1]; [1536]:float32/strided stride=[1]
#     observed backend output: [1, 1536, 128]:float32/strided stride=[196608, 128, 1]
# V02 source(s): borzoi_micro
#     source-resolved parameters: {'api': 'conv1d', 'stride': (1,), 'padding': (0,), 'dilation': (1,), 'groups': 1, 'transposed': False, 'output_padding': (0,), 'bias_present': True}
#     observed backend operator: aten.convolution.default
#     task API: torch.nn.functional.conv1d / conv_transpose1d
#     input:  [1, 1536, 8192]:float32/strided stride=[12582912, 8192, 1]; [1536, 1536, 1]:float32/strided stride=[1536, 1, 1]; [1536]:float32/strided stride=[1]
#     observed backend output: [1, 1536, 8192]:float32/strided stride=[12582912, 8192, 1]
# V03 source(s): caduceus_lm_d128_n2
#     source-resolved parameters: {'api': 'conv1d', 'stride': (1,), 'padding': (3,), 'dilation': (1,), 'groups': 256, 'transposed': False, 'output_padding': (0,), 'bias_present': True}
#     observed backend operator: aten.convolution.default
#     task API: torch.nn.functional.conv1d / conv_transpose1d
#     input:  [2, 256, 256]:float32/strided stride=[131072, 1, 512]; [256, 1, 4]:float32/strided stride=[4, 4, 1]; [256]:float32/strided stride=[1]
#     observed backend output: [2, 256, 259]:float32/strided stride=[66304, 259, 1]
# V04 source(s): deepseed_cgan_ecoli_mpra_3_laco
#     source-resolved parameters: {'api': 'conv1d', 'stride': (1,), 'padding': (6,), 'dilation': (1,), 'groups': 1, 'transposed': False, 'output_padding': (0,), 'bias_present': True}
#     observed backend operator: aten.convolution.default
#     task API: torch.nn.functional.conv1d / conv_transpose1d
#     input:  [2, 512, 165]:float32/strided stride=[84480, 165, 1]; [512, 512, 13]:float32/strided stride=[6656, 13, 1]; [512]:float32/strided stride=[1]
#     observed backend output: [2, 512, 165]:float32/strided stride=[84480, 165, 1]
# V05 source(s): drugban_vanilla
#     source-resolved parameters: {'api': 'conv1d', 'stride': (1,), 'padding': (0,), 'dilation': (1,), 'groups': 1, 'transposed': False, 'output_padding': (0,), 'bias_present': True}
#     observed backend operator: aten.convolution.default
#     task API: torch.nn.functional.conv1d / conv_transpose1d
#     input:  [2, 128, 1193]:float32/strided stride=[152704, 1193, 1]; [128, 128, 9]:float32/strided stride=[1152, 9, 1]; [128]:float32/strided stride=[1]
#     observed backend output: [2, 128, 1185]:float32/strided stride=[151680, 1185, 1]
# V06 source(s): enformer_official, isoformer_official
#     source-resolved parameters: {'api': 'conv1d', 'stride': (1,), 'padding': (0,), 'dilation': (1,), 'groups': 1, 'transposed': False, 'output_padding': (0,), 'bias_present': True}
#     observed backend operator: aten.convolution.default
#     task API: torch.nn.functional.conv1d / conv_transpose1d
#     input:  [1, 768, 196608]:float32/strided stride=[150994944, 196608, 1]; [768, 768, 1]:float32/strided stride=[768, 1, 1]; [768]:float32/strided stride=[1]
#     observed backend output: [1, 768, 196608]:float32/strided stride=[150994944, 196608, 1]
# V07 source(s): evo1_8k_base_official
#     source-resolved parameters: {'api': 'conv1d', 'stride': (1,), 'padding': (2,), 'dilation': (1,), 'groups': 12288, 'transposed': False, 'output_padding': (0,), 'bias_present': False}
#     observed backend operator: aten.convolution.default
#     task API: torch.nn.functional.conv1d / conv_transpose1d
#     input:  [1, 12288, 256]:bfloat16/strided stride=[3145728, 1, 12288]; [12288, 1, 3]:bfloat16/strided stride=[3, 3, 1]
#     observed backend output: [1, 12288, 258]:bfloat16/strided stride=[3170304, 258, 1]
# V08 source(s): hyenadna_tiny_1k_d256
#     source-resolved parameters: {'api': 'conv1d', 'stride': (1,), 'padding': (2,), 'dilation': (1,), 'groups': 768, 'transposed': False, 'output_padding': (0,), 'bias_present': True}
#     observed backend operator: aten.convolution.default
#     task API: torch.nn.functional.conv1d / conv_transpose1d
#     input:  [2, 768, 256]:float32/strided stride=[196608, 1, 768]; [768, 1, 3]:float32/strided stride=[3, 3, 1]; [768]:float32/strided stride=[1]
#     observed backend output: [2, 768, 258]:float32/strided stride=[198144, 258, 1]
# V09 source(s): rfamgen_rf00234_cmvae
#     source-resolved parameters: {'api': 'conv1d', 'stride': (1,), 'padding': (2,), 'dilation': (1,), 'groups': 1, 'transposed': False, 'output_padding': (0,), 'bias_present': True}
#     observed backend operator: aten.convolution.default
#     task API: torch.nn.functional.conv1d / conv_transpose1d
#     input:  [2, 56, 147]:float32/strided stride=[8232, 1, 56]; [5, 56, 5]:float32/strided stride=[280, 5, 1]; [5]:float32/strided stride=[1]
#     observed backend output: [2, 5, 147]:float32/strided stride=[735, 147, 1]

import torch


class Model(torch.nn.Module):
    def forward(self, input, weight, bias, stride, padding, dilation, groups):
        return torch.nn.functional.conv1d(
            input, weight, bias,
            stride=stride, padding=padding, dilation=dilation, groups=groups,
        )


def get_init_inputs():
    return []

def _make_tensor(shape, dtype_name, stride):
    dtype = getattr(torch, dtype_name)
    shape = tuple(shape)
    if any(size > 1 and step == 0 for size, step in zip(shape, stride or ())):
        base_shape = tuple(1 if step == 0 else size for size, step in zip(shape, stride))
        value = _make_tensor(base_shape, dtype_name, None).expand(shape)
        return value
    if dtype == torch.bool:
        return torch.rand(shape, device="cuda") > 0.5
    if dtype.is_floating_point:
        if stride is not None:
            value = torch.empty_strided(shape, tuple(stride), device="cuda", dtype=dtype)
            value.normal_()
            return value
        return torch.randn(shape, device="cuda", dtype=dtype)
    if dtype.is_complex:
        real_dtype = torch.float32 if dtype == torch.complex64 else torch.float64
        real = torch.randn(shape, device="cuda", dtype=real_dtype)
        imag = torch.randn(shape, device="cuda", dtype=real_dtype)
        return torch.complex(real, imag).to(dtype)
    return torch.randint(0, 4, shape, device="cuda", dtype=dtype)


def _make_nested_tensor(width):
    rows = [
        torch.randn(64, width, device="cuda"),
        torch.randn(128, width, device="cuda"),
    ]
    return torch.nested.nested_tensor(rows, device="cuda")


def _make_positive_tensor(shape, dtype_name, stride):
    return _make_tensor(shape, dtype_name, stride).abs().add_(1e-3)


def get_inputs():
    return [
        _make_tensor([1, 1536, 8192], 'float32', [12582912, 8192, 1]),
        _make_tensor([1536, 1536, 1], 'float32', [1536, 1, 1]),
        _make_tensor([1536], 'float32', [1]),
        1, 0, 1, 1,
    ]
