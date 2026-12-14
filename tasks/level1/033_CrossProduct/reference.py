# VitaKernels operator: 033_CrossProduct
# Representative model signatures; see THIRD_PARTY.md for source projects.
# V01 source(s): proteinmpnn_v_48_020
#     source-resolved parameters: {'dim': -1}
#     observed backend operator: aten.linalg_cross.default
#     task API: torch.linalg.cross
#     input:  [1, 96, 3]:float32/strided stride=[288, 3, 1]; [1, 96, 3]:float32/strided stride=[288, 3, 1]
#     observed backend output: [1, 96, 3]:float32/strided stride=[288, 3, 1]
# V02 source(s): rhodesign_ss_official
#     source-resolved parameters: {'dim': -1}
#     observed backend operator: aten.linalg_cross.default
#     task API: torch.linalg.cross
#     input:  [1, 16, 3]:float32/strided stride=[48, 3, 1]; [1, 16, 3]:float32/strided stride=[48, 3, 1]
#     observed backend output: [1, 16, 3]:float32/strided stride=[48, 3, 1]

import torch


class Model(torch.nn.Module):
    def forward(self, *args):
        return torch.linalg.cross(*args, dim=2)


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
        _make_tensor([1, 16, 3], 'float32', [48, 3, 1]),
        _make_tensor([1, 16, 3], 'float32', [48, 3, 1]),
    ]
