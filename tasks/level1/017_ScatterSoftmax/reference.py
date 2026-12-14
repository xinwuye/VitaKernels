# VitaKernels operator: 017_ScatterSoftmax
# Representative model signatures; see THIRD_PARTY.md for source projects.
# V01 source(s): pocket2mol_vn_official
#     source-resolved parameters: {'dim': 0, 'dim_size': None}
#     observed backend operator: torch-scatter::torch_scatter.scatter_softmax
#     task API: torch_scatter.scatter_softmax
#     input:  [48, 4]:float32/strided stride=[4, 1]; [48]:int64/strided stride=[1]
#     observed backend output: [48, 4]:float32/strided stride=[4, 1]

import torch
from torch_scatter import scatter_softmax


class Model(torch.nn.Module):
    def forward(self, arg0, arg1):
        return scatter_softmax(arg0, arg1, dim=0)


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
        _make_tensor([48, 4], 'float32', [4, 1]),
        _make_tensor([48], 'int64', [1]),
    ]
