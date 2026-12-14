# VitaKernels operator: 011_FullyConnectedTensorProduct__diffdock
# Representative model signatures; see THIRD_PARTY.md for source projects.
# V01 source(s): diffdock_v1_1_score_official
#     source-resolved parameters: {'irreps_in1': '48x0e + 10x1o + 10x1e + 10x0o', 'irreps_in2': '1x0e + 1x1o + 1x2e', 'irreps_out': '48x0e + 10x1o + 10x1e + 10x0o', 'internal_weights': False, 'shared_weights': False}
#     observed backend operator: e3nn::e3nn.o3.FullyConnectedTensorProduct
#     task API: e3nn.o3.FullyConnectedTensorProduct
#     input:  [48, 118]:float32/strided stride=[118, 1]; [48, 9]:float32/strided stride=[9, 1]; [48, 4164]:float32/strided stride=[4164, 1]
#     observed backend output: [48, 118]:float32/strided stride=[118, 1]
# V02 source(s): mace_multireference_official
#     source-resolved parameters: {'irreps_in1': '96x0e + 96x1o', 'irreps_in2': '2x0e', 'irreps_out': '96x0e', 'internal_weights': True, 'shared_weights': True}
#     observed backend operator: e3nn::e3nn.o3.FullyConnectedTensorProduct
#     task API: e3nn.o3.FullyConnectedTensorProduct
#     input:  [4, 384]:float64/strided stride=[384, 1]; [4, 2]:float64/strided stride=[2, 1]
#     observed backend output: [4, 96]:float64/strided stride=[96, 1]

import torch
from e3nn.o3 import FullyConnectedTensorProduct


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.operation = FullyConnectedTensorProduct([(48, (0, 1)), (10, (1, -1)), (10, (1, 1)), (10, (0, -1))], [(1, (0, 1)), (1, (1, -1)), (1, (2, 1))], [(48, (0, 1)), (10, (1, -1)), (10, (1, 1)), (10, (0, -1))], internal_weights=False, shared_weights=False)

    def forward(self, *args):
        return self.operation(*args)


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
        _make_tensor([48, 118], 'float32', [118, 1]),
        _make_tensor([48, 9], 'float32', [9, 1]),
        _make_tensor([48, 4164], 'float32', [4164, 1]),
    ]
