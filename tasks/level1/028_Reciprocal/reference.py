# VitaKernels operator: 028_Reciprocal
# Representative model signatures; see THIRD_PARTY.md for source projects.
# V01 source(s): alphafold3_pytorch_reference
#     observed backend operator: aten.reciprocal.default
#     task API: torch.reciprocal
#     input:  [1, 1, 1]:float32/strided stride=[1, 1, 1]
#     observed backend output: [1, 1, 1]:float32/strided stride=[1, 1, 1]
# V02 source(s): alphagenome_pytorch_community
#     observed backend operator: aten.reciprocal.default
#     task API: torch.reciprocal
#     input:  [64]:float32/strided stride=[1]
#     observed backend output: [64]:float32/strided stride=[1]
# V03 source(s): boltz1_full_official
#     observed backend operator: aten.reciprocal.default
#     task API: torch.reciprocal
#     input:  [1, 1, 32, 128, 1]:float32/strided stride=[4096, 4096, 128, 1, 1]
#     observed backend output: [1, 1, 32, 128, 1]:float32/strided stride=[4096, 4096, 128, 1, 1]
# V04 source(s): enformer_official, isoformer_official
#     observed backend operator: aten.reciprocal.default
#     task API: torch.reciprocal
#     input:  [1, 1, 32]:float32/strided stride=[32, 32, 1]
#     observed backend output: [1, 1, 32]:float32/strided stride=[32, 32, 1]
# V05 source(s): glue_scglue_default
#     observed backend operator: aten.reciprocal.default
#     task API: torch.reciprocal
#     input:  [4, 1]:float32/strided stride=[1, 1]
#     observed backend output: [4, 1]:float32/strided stride=[1, 1]
# V06 source(s): molformer_pubchem_light
#     observed backend operator: aten.reciprocal.default
#     task API: torch.reciprocal
#     input:  [2, 128, 12]:float32/strided stride=[1536, 1, 128]
#     observed backend output: [2, 128, 12]:float32/strided stride=[1536, 1, 128]
# V07 source(s): progen2_small
#     observed backend operator: aten.reciprocal.default
#     task API: torch.reciprocal
#     input:  [16]:float32/strided stride=[1]
#     observed backend output: [16]:float32/strided stride=[1]
# V08 source(s): scfoundation_mae_autobin
#     observed backend operator: aten.reciprocal.default
#     task API: torch.reciprocal
#     input:  [1, 8, 512]:float32/strided stride=[4096, 512, 1]
#     observed backend output: [1, 8, 512]:float32/strided stride=[4096, 512, 1]

import torch


class Model(torch.nn.Module):
    def forward(self, *args):
        return torch.reciprocal(*args)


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
        _make_tensor([64], 'float32', [1]),
    ]
