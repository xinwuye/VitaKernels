# VitaKernels operator: 025_Cos
# Representative model signatures; see THIRD_PARTY.md for source projects.
# V01 source(s): alphafold3_pytorch_reference, boltz1_full_official
#     observed backend operator: aten.cos.default
#     task API: torch.cos
#     input:  [1, 256]:float32/strided stride=[256, 1]
#     observed backend output: [1, 256]:float32/strided stride=[256, 1]
# V02 source(s): alphagenome_pytorch_community
#     observed backend operator: aten.cos.default
#     task API: torch.cos
#     input:  [1, 64, 1, 128]:float32/strided stride=[8192, 128, 128, 1]
#     observed backend output: [1, 64, 1, 128]:float32/strided stride=[8192, 128, 128, 1]
# V03 source(s): diffdock_v1_1_score_official
#     observed backend operator: aten.cos.default
#     task API: torch.cos
#     input:  [1, 32]:float32/strided stride=[32, 1]
#     observed backend output: [1, 32]:float32/strided stride=[32, 1]
# V04 source(s): esm3_sm_open_v1
#     observed backend operator: aten.cos.default
#     task API: torch.cos
#     input:  [16, 32]:float32/strided stride=[32, 1]
#     observed backend output: [16, 32]:float32/strided stride=[32, 1]
# V05 source(s): isoformer_official
#     observed backend operator: aten.cos.default
#     task API: torch.cos
#     input:  [64, 32]:float32/strided stride=[32, 1]
#     observed backend output: [64, 32]:float32/strided stride=[32, 1]
# V06 source(s): lucaone_gplm
#     observed backend operator: aten.cos.default
#     task API: torch.cos
#     input:  [16, 64]:float32/strided stride=[64, 1]
#     observed backend output: [16, 64]:float32/strided stride=[64, 1]
# V07 source(s): molformer_pubchem_light
#     observed backend operator: aten.cos.default
#     task API: torch.cos
#     input:  [128, 64]:float32/strided stride=[64, 1]
#     observed backend output: [128, 64]:float32/strided stride=[64, 1]
# V08 source(s): nucleotide_transformer_v2_50m
#     observed backend operator: aten.cos.default
#     task API: torch.cos
#     input:  [128, 32]:float32/strided stride=[32, 1]
#     observed backend output: [128, 32]:float32/strided stride=[32, 1]
# V09 source(s): pocket2mol_vn_official
#     observed backend operator: aten.cos.default
#     task API: torch.cos
#     input:  [90]:float32/strided stride=[1]
#     observed backend output: [90]:float32/strided stride=[1]
# V10 source(s): progen2_small
#     observed backend operator: aten.cos.default
#     task API: torch.cos
#     input:  [64, 16]:float32/strided stride=[16, 1]
#     observed backend output: [64, 16]:float32/strided stride=[16, 1]
# V11 source(s): rhodesign_ss_official
#     observed backend operator: aten.cos.default
#     task API: torch.cos
#     input:  [1, 16, 3]:float32/strided stride=[48, 3, 1]
#     observed backend output: [1, 16, 3]:float32/strided stride=[48, 3, 1]
# V12 source(s): rhofold_plus_official
#     observed backend operator: aten.cos.default
#     task API: torch.cos
#     input:  [32, 32]:float32/strided stride=[32, 1]
#     observed backend output: [32, 32]:float32/strided stride=[32, 1]
# V13 source(s): torchmd_net_et_qm9
#     observed backend operator: aten.cos.default
#     task API: torch.cos
#     input:  [384]:float32/strided stride=[1]
#     observed backend output: [384]:float32/strided stride=[1]

import torch


class Model(torch.nn.Module):
    def forward(self, *args):
        return torch.cos(*args)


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
        _make_tensor([64, 32], 'float32', [32, 1]),
    ]
