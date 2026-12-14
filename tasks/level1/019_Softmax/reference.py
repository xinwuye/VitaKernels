# VitaKernels operator: 019_Softmax
# Representative model signatures; see THIRD_PARTY.md for source projects.
# V01 source(s): alphafold3_pytorch_reference, boltz1_full_official
#     observed backend operator: aten._softmax.default
#     task API: torch.softmax
#     source-resolved parameters: {'dim': -1}
#     resolved case: last-axis softmax (former U -> A, ignoring stride).
#     input:  [8, 4, 8, 8]:float32/strided stride=[256, 64, 8, 1]
#     observed backend output: [8, 4, 8, 8]:float32/strided stride=[256, 64, 8, 1]
# V02 source(s): alphagenome_pytorch_community, molt5_small
#     observed backend operator: aten._softmax.default
#     task API: torch.softmax
#     source-resolved parameters: {'dim': -1}
#     resolved case: last-axis softmax (former U -> A, ignoring stride).
#     input:  [1, 8, 64, 64]:float32/strided stride=[32768, 4096, 64, 1]
#     observed backend output: [1, 8, 64, 64]:float32/strided stride=[32768, 4096, 64, 1]
# V03 source(s): biot5_plus_base
#     source-resolved parameters: {'dim': 3}
#     observed backend operator: aten._softmax.default
#     task API: torch.softmax
#     input:  [1, 12, 32, 32]:float32/strided stride=[12288, 1024, 32, 1]
#     observed backend output: [1, 12, 32, 32]:float32/strided stride=[12288, 1024, 32, 1]
# V04 source(s): borzoi_micro
#     source-resolved parameters: {'dim': 3}
#     observed backend operator: aten._softmax.default
#     task API: torch.softmax
#     input:  [1, 8, 4096, 4096]:float32/strided stride=[134217728, 16777216, 4096, 1]
#     observed backend output: [1, 8, 4096, 4096]:float32/strided stride=[134217728, 16777216, 4096, 1]
# V05 source(s): deepseed_cgan_ecoli_mpra_3_laco
#     source-resolved parameters: {'dim': 1}
#     observed backend operator: aten._softmax.default
#     task API: torch.softmax
#     input:  [2, 4, 165]:float32/strided stride=[660, 165, 1]
#     observed backend output: [2, 4, 165]:float32/strided stride=[660, 165, 1]
# V06 source(s): dnabert2_117m
#     source-resolved parameters: {'dim': 3}
#     observed backend operator: aten._softmax.default
#     task API: torch.softmax
#     input:  [1, 12, 128, 128]:float32/strided stride=[196608, 16384, 128, 1]
#     observed backend output: [1, 12, 128, 128]:float32/strided stride=[196608, 16384, 128, 1]
# V07 source(s): enformer_official
#     observed backend operator: aten._softmax.default
#     task API: torch.softmax
#     source-resolved parameters: {'dim': -1}
#     resolved case: last-axis softmax (former U -> A, ignoring stride).
#     input:  [1, 8, 1536, 1536]:float32/strided stride=[18874368, 2359296, 1536, 1]
#     observed backend output: [1, 8, 1536, 1536]:float32/strided stride=[18874368, 2359296, 1536, 1]
# V08 source(s): esm2_t6_8m
#     source-resolved parameters: {'dim': 2}
#     observed backend operator: aten._softmax.default
#     task API: torch.softmax
#     input:  [40, 128, 128]:float32/strided stride=[16384, 128, 1]
#     observed backend output: [40, 128, 128]:float32/strided stride=[16384, 128, 1]
# V09 source(s): esm3_sm_open_v1
#     source-resolved parameters: {'dim': 3}
#     observed backend operator: aten._softmax.default
#     task API: torch.softmax
#     input:  [1, 256, 16, 16]:float32/strided stride=[65536, 256, 16, 1]
#     observed backend output: [1, 256, 16, 16]:float32/strided stride=[65536, 256, 16, 1]
# V10 source(s): geneformer_v1_10m
#     source-resolved parameters: {'dim': 3}
#     observed backend operator: aten._softmax.default
#     task API: torch.softmax
#     input:  [2, 4, 256, 256]:float32/strided stride=[262144, 65536, 256, 1]
#     observed backend output: [2, 4, 256, 256]:float32/strided stride=[262144, 65536, 256, 1]
# V11 source(s): generna_medium_pretraining, nucleotide_transformer_v2_50m
#     source-resolved parameters: {'dim': 3}
#     observed backend operator: aten._softmax.default
#     task API: torch.softmax
#     input:  [1, 16, 128, 128]:float32/strided stride=[262144, 16384, 128, 1]
#     observed backend output: [1, 16, 128, 128]:float32/strided stride=[262144, 16384, 128, 1]
# V12 source(s): glue_scglue_default
#     source-resolved parameters: {'dim': 1}
#     observed backend operator: aten._softmax.default
#     task API: torch.softmax
#     input:  [4, 32]:float32/strided stride=[32, 1]
#     observed backend output: [4, 32]:float32/strided stride=[32, 1]
# V13 source(s): isoformer_official
#     observed backend operator: aten._softmax.default
#     task API: torch.softmax
#     source-resolved parameters: {'dim': -1}
#     resolved case: last-axis softmax (former U -> A, ignoring stride).
#     input:  [1, 20, 64, 64]:float32/strided stride=[81920, 4096, 64, 1]
#     observed backend output: [1, 20, 64, 64]:float32/strided stride=[81920, 4096, 64, 1]
# V14 source(s): kpgt_base
#     source-resolved parameters: {'dim': 1}
#     observed backend operator: aten._softmax.default
#     task API: torch.softmax
#     input:  [18, 68, 12]:float32/strided stride=[816, 12, 1]
#     observed backend output: [18, 68, 12]:float32/strided stride=[816, 12, 1]
# V15 source(s): lucaone_gplm
#     source-resolved parameters: {'dim': 3}
#     observed backend operator: aten._softmax.default
#     task API: torch.softmax
#     input:  [1, 40, 16, 16]:float32/strided stride=[10240, 256, 16, 1]
#     observed backend output: [1, 40, 16, 16]:float32/strided stride=[10240, 256, 16, 1]
# V16 source(s): marsgt_hgt
#     source-resolved parameters: {'dim': 0}
#     observed backend operator: aten._softmax.default
#     task API: torch.softmax
#     input:  [8, 4]:float32/strided stride=[4, 1]
#     observed backend output: [8, 4]:float32/strided stride=[4, 1]
# V17 source(s): molgpt_moses_unconditional
#     source-resolved parameters: {'dim': 3}
#     observed backend operator: aten._softmax.default
#     task API: torch.softmax
#     input:  [4, 8, 54, 54]:float32/strided stride=[23328, 2916, 54, 1]
#     observed backend output: [4, 8, 54, 54]:float32/strided stride=[23328, 2916, 54, 1]
# V18 source(s): msa_transformer_t12_100m, rna_msm_t10
#     source-resolved parameters: {'dim': 4}
#     observed backend operator: aten._softmax.default
#     task API: torch.softmax
#     input:  [12, 64, 1, 8, 8]:float32/strided stride=[4096, 64, 64, 8, 1]
#     observed backend output: [12, 64, 1, 8, 8]:float32/strided stride=[4096, 64, 64, 8, 1]
# V19 source(s): ontoprotein_protbert_mlm, progen2_small
#     source-resolved parameters: {'dim': 3}
#     observed backend operator: aten._softmax.default
#     task API: torch.softmax
#     input:  [1, 16, 64, 64]:float32/strided stride=[65536, 4096, 64, 1]
#     observed backend output: [1, 16, 64, 64]:float32/strided stride=[65536, 4096, 64, 1]
# V20 source(s): openfold_model_1
#     observed backend operator: aten._softmax.default
#     task API: torch.softmax
#     source-resolved parameters: {'dim': -1}
#     resolved case: last-axis softmax (former U -> A, ignoring stride).
#     input:  [16, 4, 16, 16]:float32/strided stride=[1024, 256, 16, 1]
#     observed backend output: [16, 4, 16, 16]:float32/strided stride=[1024, 256, 16, 1]
# V21 source(s): pocket2mol_vn_official
#     observed backend operator: aten._softmax.default
#     task API: torch.softmax
#     source-resolved parameters: {'dim': 1}
#     resolved case: last-axis softmax for rank 2 (former U -> A, ignoring stride).
#     input:  [3, 3]:float32/strided stride=[3, 1]
#     observed backend output: [3, 3]:float32/strided stride=[3, 1]
# V22 source(s): rhodesign_ss_official
#     observed backend operator: aten._softmax.default
#     task API: torch.softmax
#     source-resolved parameters: {'dim': -1}
#     resolved case: last-axis softmax (former U -> A, ignoring stride).
#     input:  [4, 17, 16]:float32/strided stride=[272, 16, 1]
#     observed backend output: [4, 17, 16]:float32/strided stride=[272, 16, 1]
# V23 source(s): rhofold_plus_official
#     observed backend operator: aten._softmax.default
#     task API: torch.softmax
#     source-resolved parameters: {'dim': -1}
#     resolved case: last-axis softmax (former U -> A, ignoring stride).
#     input:  [1, 32, 4, 32, 32]:float32/strided stride=[131072, 4096, 1024, 32, 1]
#     observed backend output: [1, 32, 4, 32, 32]:float32/strided stride=[131072, 4096, 1024, 32, 1]
# V24 source(s): rinalmo_micro
#     source-resolved parameters: {'dim': 3}
#     observed backend operator: aten._softmax.default
#     task API: torch.softmax
#     input:  [1, 20, 128, 128]:float32/strided stride=[327680, 16384, 128, 1]
#     observed backend output: [1, 20, 128, 128]:float32/strided stride=[327680, 16384, 128, 1]
# V25 source(s): rna_fm_t12
#     source-resolved parameters: {'dim': 2}
#     observed backend operator: aten._softmax.default
#     task API: torch.softmax
#     input:  [20, 64, 64]:float32/strided stride=[4096, 64, 1]
#     observed backend output: [20, 64, 64]:float32/strided stride=[4096, 64, 1]
# V26 source(s): scfoundation_mae_autobin
#     observed backend operator: aten._softmax.default
#     task API: torch.softmax
#     source-resolved parameters: {'dim': -1}
#     resolved case: last-axis softmax (former U -> A, ignoring stride).
#     input:  [1, 512, 100]:float32/strided stride=[51200, 100, 1]
#     observed backend output: [1, 512, 100]:float32/strided stride=[51200, 100, 1]
# V27 source(s): scmvp_multiview_attention
#     source-resolved parameters: {'dim': 1}
#     observed backend operator: aten._softmax.default
#     task API: torch.softmax
#     input:  [4, 5]:float32/strided stride=[5, 1]
#     observed backend output: [4, 5]:float32/strided stride=[5, 1]
# V28 source(s): sigra_transimg
#     source-resolved parameters: {'dim': 0}
#     observed backend operator: aten._softmax.default
#     task API: torch.softmax
#     input:  [6]:float32/strided stride=[1]
#     observed backend output: [6]:float32/strided stride=[1]
# V29 source(s): splicebert_510nt
#     source-resolved parameters: {'dim': 3}
#     observed backend operator: aten._softmax.default
#     task API: torch.softmax
#     input:  [2, 16, 128, 128]:float32/strided stride=[262144, 16384, 128, 1]
#     observed backend output: [2, 16, 128, 128]:float32/strided stride=[262144, 16384, 128, 1]
# V30 source(s): unimol_molecule_base
#     source-resolved parameters: {'dim': 2}
#     observed backend operator: aten._softmax.default
#     task API: torch.softmax
#     input:  [128, 64, 64]:float32/strided stride=[4096, 64, 1]
#     observed backend output: [128, 64, 64]:float32/strided stride=[4096, 64, 1]

import torch


class Model(torch.nn.Module):
    def forward(self, input, dim):
        return torch.softmax(input, dim=dim, dtype=None)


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
        _make_tensor([1, 8, 4096, 4096], 'float32', [134217728, 16777216, 4096, 1]),
        -1,
    ]
