# VitaKernels operator: 030_AmaxReduction
# Representative model signatures; see THIRD_PARTY.md for source projects.
# V01 source(s): alphafold3_pytorch_reference
#     source-resolved parameters: {'dim': None, 'keepdim': False}
#     observed backend operator: aten.amax.default
#     task API: torch.amax
#     input:  [1]:int64/strided stride=[1]
#     observed backend output: []:int64/strided stride=[]
# V02 source(s): enformer_official, isoformer_official
#     source-resolved parameters: {'dim': -1, 'keepdim': True}
#     observed backend operator: aten.amax.default
#     task API: torch.amax
#     input:  [1, 3071, 32]:float32/strided stride=[98272, 32, 1]
#     observed backend output: [1, 3071, 1]:float32/strided stride=[3071, 1, 1]

import torch


class Model(torch.nn.Module):
    def forward(self, *args):
        return torch.amax(*args)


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
        _make_tensor([1, 3071, 32], 'float32', [98272, 32, 1]),
        [-1],
        True,
    ]
