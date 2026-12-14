# VitaKernels operator: 022_FFTRealToComplex
# Representative model signatures; see THIRD_PARTY.md for source projects.
# V01 source(s): evo1_8k_base_official
#     source-resolved parameters: {'api': 'torch.fft.rfft', 'dim': -1, 'n': 512, 'norm': 'backward', 'onesided': True}
#     observed backend operator: aten._fft_r2c.default
#     task API: torch.fft.rfftn / fftn
#     input:  [1, 4096, 512]:float32/strided stride=[2097152, 512, 1]
#     observed backend output: [1, 4096, 257]:complex64/strided stride=[1052672, 257, 1]
# V02 source(s): hyenadna_tiny_1k_d256
#     source-resolved parameters: {'api': 'torch.fft.rfft', 'dim': -1, 'n': 512, 'norm': 'backward', 'onesided': True}
#     observed backend operator: aten._fft_r2c.default
#     task API: torch.fft.rfftn / fftn
#     input:  [2, 256, 512]:float32/strided stride=[131072, 512, 1]
#     observed backend output: [2, 256, 257]:complex64/strided stride=[65792, 257, 1]

import torch


class Model(torch.nn.Module):
    def forward(self, input, dim):
        return torch.fft.rfftn(input, dim=dim, norm='backward')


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
        _make_tensor([1, 4096, 512], 'float32', [2097152, 512, 1]),
        [2],
    ]
