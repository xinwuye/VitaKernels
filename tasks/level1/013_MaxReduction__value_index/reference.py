# VitaKernels operator: 013_MaxReduction__value_index
# Representative model signatures; see THIRD_PARTY.md for source projects.
# V01 source(s): boltz1_full_official
#     observed backend operator: aten.max.dim
#     task API: torch.max
#     input:  [1, 8]:float32/strided stride=[8, 1]
#     observed backend output: [1]:float32/strided stride=[1]; [1]:int64/strided stride=[1]
# V02 source(s): diffdock_v1_1_score_official
#     observed backend operator: aten.max.default
#     task API: torch.max
#     input:  [6]:int64/strided stride=[1]
#     observed backend output: []:int64/strided stride=[]
# V03 source(s): drugban_vanilla
#     observed backend operator: aten.max.default
#     task API: torch.max
#     input:  [2, 1200]:int64/strided stride=[1200, 1]
#     observed backend output: []:int64/strided stride=[]
# V04 source(s): esm2_t6_8m, gp_molformer_uniq, molformer_pubchem_light, splicebert_510nt
#     observed backend operator: aten.max.default
#     task API: torch.max
#     input:  [2, 128]:int64/strided stride=[128, 1]
#     observed backend output: []:int64/strided stride=[]
# V05 source(s): geneformer_v1_10m
#     observed backend operator: aten.max.default
#     task API: torch.max
#     input:  [2, 256]:int64/strided stride=[256, 1]
#     observed backend output: []:int64/strided stride=[]
# V06 source(s): glue_scglue_default
#     observed backend operator: aten.max.default
#     task API: torch.max
#     input:  [2, 112]:int64/strided stride=[112, 1]
#     observed backend output: []:int64/strided stride=[]
# V07 source(s): isoformer_official, ontoprotein_protbert_mlm
#     observed backend operator: aten.max.default
#     task API: torch.max
#     input:  [1, 64]:int64/strided stride=[64, 1]
#     observed backend output: []:int64/strided stride=[]
# V08 source(s): kpgt_base
#     observed backend operator: aten.max.default
#     task API: torch.max
#     input:  [2, 68]:int64/strided stride=[68, 1]
#     observed backend output: []:int64/strided stride=[]
# V09 source(s): molebert_gin_graphpred
#     observed backend operator: aten.max.default
#     task API: torch.max
#     input:  [64]:int64/strided stride=[1]
#     observed backend output: []:int64/strided stride=[]
# V10 source(s): msa_transformer_t12_100m, rna_msm_t10
#     observed backend operator: aten.max.default
#     task API: torch.max
#     input:  [1, 8, 64]:int64/strided stride=[512, 64, 1]
#     observed backend output: []:int64/strided stride=[]
# V11 source(s): nicheformer_pretrain
#     observed backend operator: aten.max.default
#     task API: torch.max
#     input:  [1, 1500]:int64/strided stride=[1500, 1]
#     observed backend output: []:int64/strided stride=[]
# V12 source(s): nucleotide_transformer_v2_50m
#     observed backend operator: aten.max.default
#     task API: torch.max
#     input:  [1, 128]:int64/strided stride=[128, 1]
#     observed backend output: []:int64/strided stride=[]
# V13 source(s): pocket2mol_vn_official
#     observed backend operator: aten.max.default
#     task API: torch.max
#     input:  [48, 4]:int64/strided stride=[1, 0]
#     observed backend output: []:int64/strided stride=[]
# V14 source(s): proteinmpnn_v_48_020
#     observed backend operator: aten.max.dim
#     task API: torch.max
#     input:  [1, 96, 96]:float32/strided stride=[9216, 96, 1]
#     observed backend output: [1, 96, 1]:float32/strided stride=[96, 1, 1]; [1, 96, 1]:int64/strided stride=[96, 1, 1]
# V15 source(s): scfoundation_mae_autobin
#     observed backend operator: aten.max.default
#     task API: torch.max
#     input:  [1, 8, 512, 266]:float32/strided stride=[1089536, 136192, 266, 1]
#     observed backend output: []:float32/strided stride=[]

import torch


class Model(torch.nn.Module):
    def forward(self, input, dim, keepdim):
        result = torch.max(input, dim=dim, keepdim=keepdim)
        return result.values, result.indices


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
        _make_tensor([1, 96, 96], 'float32', [9216, 96, 1]),
        -1,
        True,
    ]
