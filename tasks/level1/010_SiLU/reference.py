# VitaKernels operator: 010_SiLU
# Representative model signatures; see THIRD_PARTY.md for source projects.
# V01 source(s): alphafold3_pytorch_reference
#     observed backend operator: aten.silu.default
#     task API: torch.nn.functional.silu
#     input:  [1, 8, 8, 256]:float32/strided stride=[32768, 4096, 512, 1]
#     observed backend output: [1, 8, 8, 256]:float32/strided stride=[16384, 2048, 256, 1]
# V02 source(s): boltz1_full_official
#     observed backend operator: aten.silu.default
#     task API: torch.nn.functional.silu
#     input:  [1, 8, 8, 512]:float32/strided stride=[32768, 4096, 512, 1]
#     observed backend output: [1, 8, 8, 512]:float32/strided stride=[32768, 4096, 512, 1]
# V03 source(s): caduceus_lm_d128_n2
#     observed backend operator: aten.silu.default
#     task API: torch.nn.functional.silu
#     input:  [2, 256]:float32/strided stride=[131072, 1]
#     observed backend output: [2, 256]:float32/strided stride=[256, 1]
# V04 source(s): esm3_sm_open_v1
#     observed backend operator: aten.silu.default
#     task API: torch.nn.functional.silu
#     input:  [1, 16, 4096]:float32/strided stride=[131072, 8192, 1]
#     observed backend output: [1, 16, 4096]:float32/strided stride=[65536, 4096, 1]
# V05 source(s): isoformer_official
#     observed backend operator: aten.silu.default
#     task API: torch.nn.functional.silu
#     input:  [1, 64, 3072]:float32/strided stride=[393216, 6144, 1]
#     observed backend output: [1, 64, 3072]:float32/strided stride=[196608, 3072, 1]
# V06 source(s): mace_multireference_official
#     observed backend operator: aten.silu.default
#     task API: torch.nn.functional.silu
#     input:  [12, 64]:float64/strided stride=[64, 1]
#     observed backend output: [12, 64]:float64/strided stride=[64, 1]
# V07 source(s): nucleotide_transformer_v2_50m
#     observed backend operator: aten.silu.default
#     task API: torch.nn.functional.silu
#     input:  [1, 128, 2048]:float32/strided stride=[524288, 4096, 1]
#     observed backend output: [1, 128, 2048]:float32/strided stride=[262144, 2048, 1]
# V08 source(s): rhofold_plus_official
#     observed backend operator: aten.silu.default
#     task API: torch.nn.functional.silu
#     input:  [23, 32, 32, 258]:float32/strided stride=[264192, 8256, 258, 1]
#     observed backend output: [23, 32, 32, 258]:float32/strided stride=[264192, 8256, 258, 1]
# V09 source(s): torchmd_net_et_qm9
#     observed backend operator: aten.silu.default
#     task API: torch.nn.functional.silu
#     input:  [384, 768]:float32/strided stride=[768, 1]
#     observed backend output: [384, 768]:float32/strided stride=[768, 1]

import torch


class Model(torch.nn.Module):
    def forward(self, *args):
        return torch.nn.functional.silu(*args)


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
        _make_tensor([23, 32, 32, 258], 'float32', [264192, 8256, 258, 1]),
    ]
