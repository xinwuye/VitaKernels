# VitaKernels operator: 008_MeanReduction
# Representative model signatures; see THIRD_PARTY.md for source projects.
# V01 source(s): alphagenome_pytorch_community
#     source-resolved parameters: {'dim': (-1,), 'keepdim': True, 'dtype': None}
#     observed backend operator: aten.mean.dim
#     task API: torch.mean
#     input:  [1, 64, 8, 128]:float32/strided stride=[65536, 1024, 128, 1]
#     observed backend output: [1, 64, 8, 1]:float32/strided stride=[512, 8, 1, 1]
# V02 source(s): biot5_plus_base
#     source-resolved parameters: {'dim': -1, 'keepdim': True, 'dtype': None}
#     observed backend operator: aten.mean.dim
#     task API: torch.mean
#     input:  [1, 32, 768]:float32/strided stride=[24576, 768, 1]
#     observed backend output: [1, 32, 1]:float32/strided stride=[32, 1, 1]
# V03 source(s): caduceus_lm_d128_n2
#     source-resolved parameters: {'dim': -1, 'keepdim': True, 'dtype': None}
#     observed backend operator: aten.mean.dim
#     task API: torch.mean
#     input:  [2, 256, 128]:float32/strided stride=[32768, 128, 1]
#     observed backend output: [2, 256, 1]:float32/strided stride=[256, 1, 1]
# V04 source(s): esm2_t6_8m
#     source-resolved parameters: {'dim': 0, 'keepdim': False, 'dtype': None}
#     observed backend operator: aten.mean.dim
#     task API: torch.mean
#     input:  [20, 2, 128, 128]:float32/strided stride=[16384, 327680, 128, 1]
#     observed backend output: [2, 128, 128]:float32/strided stride=[16384, 128, 1]
# V05 source(s): molt5_small
#     source-resolved parameters: {'dim': -1, 'keepdim': True, 'dtype': None}
#     observed backend operator: aten.mean.dim
#     task API: torch.mean
#     input:  [1, 64, 512]:float32/strided stride=[32768, 512, 1]
#     observed backend output: [1, 64, 1]:float32/strided stride=[64, 1, 1]
# V06 source(s): pocket2mol_vn_official
#     source-resolved parameters: {'dim': None, 'keepdim': False, 'dtype': None}
#     observed backend operator: aten.mean.default
#     task API: torch.mean
#     input:  [3]:float32/strided stride=[1]
#     observed backend output: []:float32/strided stride=[]
# V07 source(s): rhodesign_ss_official
#     source-resolved parameters: {'dim': 0, 'keepdim': False, 'dtype': None}
#     observed backend operator: aten.mean.dim
#     task API: torch.mean
#     input:  [4, 1, 17, 16]:float32/strided stride=[272, 1088, 16, 1]
#     observed backend output: [1, 17, 16]:float32/strided stride=[272, 16, 1]
# V08 source(s): rhofold_plus_official
#     source-resolved parameters: {'dim': 1, 'keepdim': False, 'dtype': None}
#     observed backend operator: aten.mean.dim
#     task API: torch.mean
#     input:  [1, 20, 32, 32]:float32/strided stride=[20480, 1024, 32, 1]
#     observed backend output: [1, 32, 32]:float32/strided stride=[1024, 32, 1]
# V09 source(s): rna_fm_t12
#     source-resolved parameters: {'dim': 0, 'keepdim': False, 'dtype': None}
#     observed backend operator: aten.mean.dim
#     task API: torch.mean
#     input:  [20, 1, 64, 64]:float32/strided stride=[4096, 81920, 64, 1]
#     observed backend output: [1, 64, 64]:float32/strided stride=[4096, 64, 1]
# V10 source(s): scgpt_finetune_integration
#     source-resolved parameters: {'dim': None, 'keepdim': False, 'dtype': None}
#     observed backend operator: aten.mean.default
#     task API: torch.mean
#     input:  [2, 2]:float32/strided stride=[2, 1]
#     observed backend output: []:float32/strided stride=[]
# V11 source(s): unimol_molecule_base
#     source-resolved parameters: {'dim': None, 'keepdim': False, 'dtype': None}
#     observed backend operator: aten.mean.default
#     task API: torch.mean
#     input:  [2]:float32/strided stride=[1]
#     observed backend output: []:float32/strided stride=[]

import torch


class Model(torch.nn.Module):
    def forward(self, *args):
        return torch.mean(*args)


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
        _make_tensor([1, 64, 8, 128], 'float32', [65536, 1024, 128, 1]),
        [3],
        True,
    ]
