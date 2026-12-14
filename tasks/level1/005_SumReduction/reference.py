# VitaKernels operator: 005_SumReduction
# Representative model signatures; see THIRD_PARTY.md for source projects.
# V01 source(s): alphafold3_pytorch_reference
#     source-resolved parameters: {'dim': -1, 'keepdim': False, 'dtype': None}
#     observed backend operator: aten.sum.dim_IntList
#     task API: torch.sum
#     input:  [1, 8]:int64/strided stride=[8, 1]
#     observed backend output: [1]:int64/strided stride=[1]
# V02 source(s): boltz1_full_official
#     observed backend operator: aten.sum.dim_IntList
#     task API: torch.sum
#     source-resolved parameters: {'dim': -1, 'keepdim': False}
#     resolved case: last-axis sum, drop dimension (former U -> B, ignoring stride).
#     input:  [1, 8, 8]:float32/strided stride=[64, 8, 1]
#     observed backend output: [1, 8]:float32/strided stride=[8, 1]
# V03 source(s): caduceus_lm_d128_n2
#     source-resolved parameters: {'dim': -1, 'keepdim': False, 'dtype': None}
#     observed backend operator: aten.sum.dim_IntList
#     task API: torch.sum
#     input:  [2, 256, 16]:float32/strided stride=[4096, 16, 1]
#     observed backend output: [2, 256]:float32/strided stride=[256, 1]
# V04 source(s): diffdock_v1_1_score_official
#     source-resolved parameters: {'dim': None, 'keepdim': False, 'dtype': None}
#     observed backend operator: aten.sum.default
#     task API: torch.sum
#     input:  [12]:bool/strided stride=[1]
#     observed backend output: []:int64/strided stride=[]
# V05 source(s): enformer_official, isoformer_official
#     source-resolved parameters: {'dim': 2, 'keepdim': False, 'dtype': None}
#     observed backend operator: aten.sum.dim_IntList
#     task API: torch.sum
#     input:  [1, 98304, 2, 768]:float32/strided stride=[196608, 2, 1, 196608]
#     observed backend output: [1, 98304, 768]:float32/strided stride=[75497472, 768, 1]
# V06 source(s): esm2_t6_8m
#     source-resolved parameters: {'dim': -1, 'keepdim': False, 'dtype': None}
#     observed backend operator: aten.sum.dim_IntList
#     task API: torch.sum
#     input:  [2, 128]:bool/strided stride=[128, 1]
#     observed backend output: [2]:int64/strided stride=[1]
# V07 source(s): esm3_sm_open_v1
#     observed backend operator: aten.sum.dim_IntList
#     task API: torch.sum
#     source-resolved parameters: {'dim': 2, 'keepdim': False}
#     resolved case: middle-axis sum, drop dimension (former U -> E, ignoring stride).
#     input:  [1, 16, 16, 1536]:float32/strided stride=[393216, 24576, 1536, 1]
#     observed backend output: [1, 16, 1536]:float32/strided stride=[24576, 1536, 1]
# V08 source(s): evo1_8k_base_official
#     source-resolved parameters: {'dim': 1, 'keepdim': False, 'dtype': None}
#     observed backend operator: aten.sum.dim_IntList
#     task API: torch.sum
#     input:  [4096, 8, 256]:float32/strided stride=[4096, 512, 2]
#     observed backend output: [4096, 256]:float32/strided stride=[256, 1]
# V09 source(s): glue_scglue_default
#     source-resolved parameters: {'dim': 1, 'keepdim': False, 'dtype': None}
#     observed backend operator: aten.sum.dim_IntList
#     task API: torch.sum
#     input:  [112, 50]:float32/strided stride=[50, 1]
#     observed backend output: [112]:float32/strided stride=[1]
# V10 source(s): kpgt_base
#     source-resolved parameters: {'dim': -1, 'keepdim': False, 'dtype': None}
#     observed backend operator: aten.sum.dim_IntList
#     task API: torch.sum
#     input:  [68, 12, 64]:float32/strided stride=[768, 64, 1]
#     observed backend output: [68, 12]:float32/strided stride=[12, 1]
# V11 source(s): mace_multireference_official
#     contract-resolved parameters: {'dim': 1, 'keepdim': True, 'dtype': None}
#     observed backend operator: aten.sum.dim_IntList
#     task API: torch.sum
#     input:  [4, 1, 96]:float64/strided stride=[96, 96, 1]
#     observed backend output: [4, 1, 96]:float64/strided stride=[96, 96, 1]
# V12 source(s): marsgt_hgt
#     source-resolved parameters: {'dim': -1, 'keepdim': False, 'dtype': None}
#     observed backend operator: aten.sum.dim_IntList
#     task API: torch.sum
#     input:  [128, 4, 16]:float32/strided stride=[64, 16, 1]
#     observed backend output: [128, 4]:float32/strided stride=[4, 1]
# V13 source(s): molebert_gin_graphpred
#     source-resolved parameters: {'dim': 0, 'keepdim': False, 'dtype': None}
#     observed backend operator: aten.sum.dim_IntList
#     task API: torch.sum
#     input:  [64, 2]:float32/strided stride=[2, 1]
#     observed backend output: [2]:float32/strided stride=[1]
# V14 source(s): molformer_pubchem_light
#     source-resolved parameters: {'dim': 1, 'keepdim': False, 'dtype': None}
#     observed backend operator: aten.sum.dim_IntList
#     task API: torch.sum
#     input:  [2, 128, 12, 32]:float32/strided stride=[49152, 384, 32, 1]
#     observed backend output: [2, 12, 32]:float32/strided stride=[384, 32, 1]
# V15 source(s): openfold_model_1
#     source-resolved parameters: {'dim': -1, 'keepdim': False, 'dtype': None}
#     observed backend operator: aten.sum.dim_IntList
#     task API: torch.sum
#     input:  [16, 14, 8]:float32/strided stride=[1008, 72, 9]
#     observed backend output: [16, 14]:float32/strided stride=[14, 1]
# V16 source(s): pocket2mol_vn_official
#     source-resolved parameters: {'dim': -1, 'keepdim': True, 'dtype': None}
#     observed backend operator: aten.sum.dim_IntList
#     task API: torch.sum
#     input:  [90, 64, 3]:float32/strided stride=[192, 1, 64]
#     observed backend output: [90, 64, 1]:float32/strided stride=[64, 1, 1]
# V17 source(s): proteinmpnn_v_48_020
#     source-resolved parameters: {'dim': -1, 'keepdim': False, 'dtype': None}
#     observed backend operator: aten.sum.dim_IntList
#     task API: torch.sum
#     input:  [1, 96, 96, 3]:float32/strided stride=[27648, 288, 3, 1]
#     observed backend output: [1, 96, 96]:float32/strided stride=[9216, 96, 1]
# V18 source(s): rhodesign_ss_official
#     source-resolved parameters: {'dim': -1, 'keepdim': True, 'dtype': None}
#     observed backend operator: aten.sum.dim_IntList
#     task API: torch.sum
#     input:  [1, 16, 3]:float32/strided stride=[48, 3, 1]
#     observed backend output: [1, 16, 1]:float32/strided stride=[16, 1, 1]
# V19 source(s): rhofold_plus_official
#     observed backend operator: aten.sum.dim_IntList
#     task API: torch.sum
#     source-resolved parameters: {'dim': 2, 'keepdim': False}
#     resolved case: last-axis sum, drop dimension (former U -> B, ignoring stride).
#     input:  [8, 3, 3]:float32/strided stride=[9, 3, 1]
#     observed backend output: [8, 3]:float32/strided stride=[3, 1]
# V20 source(s): rinalmo_micro
#     source-resolved parameters: {'dim': -1, 'keepdim': False, 'dtype': None}
#     observed backend operator: aten.sum.dim_IntList
#     task API: torch.sum
#     input:  [1, 128]:bool/strided stride=[128, 1]
#     observed backend output: [1]:int64/strided stride=[1]
# V21 source(s): rna_fm_t12
#     source-resolved parameters: {'dim': -1, 'keepdim': False, 'dtype': None}
#     observed backend operator: aten.sum.dim_IntList
#     task API: torch.sum
#     input:  [1, 64]:bool/strided stride=[64, 1]
#     observed backend output: [1]:int64/strided stride=[1]
# V22 source(s): scfoundation_mae_autobin
#     source-resolved parameters: {'dim': -1, 'keepdim': False, 'dtype': None}
#     observed backend operator: aten.sum.dim_IntList
#     task API: torch.sum
#     input:  [1, 8, 512, 64]:float32/strided stride=[262144, 64, 512, 1]
#     observed backend output: [1, 8, 512]:float32/strided stride=[4096, 512, 1]
# V23 source(s): scmvp_multiview_attention
#     source-resolved parameters: {'dim': 1, 'keepdim': False, 'dtype': None}
#     observed backend operator: aten.sum.dim_IntList
#     task API: torch.sum
#     input:  [4, 20, 5]:float32/strided stride=[100, 5, 1]
#     observed backend output: [4, 5]:float32/strided stride=[5, 1]
# V24 source(s): scprotein_stage2_gcn
#     source-resolved parameters: {'dim': 0, 'keepdim': False, 'dtype': None}
#     observed backend operator: aten.sum.dim_IntList
#     task API: torch.sum
#     input:  [1280, 256]:float32/strided stride=[256, 1]
#     observed backend output: [256]:float32/strided stride=[1]
# V25 source(s): sigra_transimg
#     source-resolved parameters: {'dim': -1, 'keepdim': False, 'dtype': None}
#     observed backend operator: aten.sum.dim_IntList
#     task API: torch.sum
#     input:  [144, 512]:float32/strided stride=[512, 1]
#     observed backend output: [144]:float32/strided stride=[1]
# V26 source(s): torchmd_net_et_qm9
#     source-resolved parameters: {'dim': -1, 'keepdim': False, 'dtype': None}
#     observed backend operator: aten.sum.dim_IntList
#     task API: torch.sum
#     input:  [384, 8, 32]:float32/strided stride=[256, 32, 1]
#     observed backend output: [384, 8]:float32/strided stride=[8, 1]
# V27 source(s): unimol_molecule_base
#     source-resolved parameters: {'dim': (-1, -2), 'keepdim': False, 'dtype': None}
#     observed backend operator: aten.sum.dim_IntList
#     task API: torch.sum
#     input:  [2, 64, 64]:float32/strided stride=[4096, 64, 1]
#     observed backend output: [2]:float32/strided stride=[1]

import torch


class Model(torch.nn.Module):
    def forward(self, *args):
        return torch.sum(*args)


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
        _make_tensor([1, 98304, 2, 768], 'float32', [196608, 2, 1, 196608]),
        [2],
    ]
