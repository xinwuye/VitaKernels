# VitaKernels operator: 004_BMM
# Representative model signatures; see THIRD_PARTY.md for source projects.
# V01 source(s): alphafold3_pytorch_reference, boltz1_full_official
#     observed backend operator: aten.bmm.default
#     task API: torch.bmm
#     input:  [32, 8, 32]:float32/strided stride=[256, 32, 1]; [32, 32, 8]:float32/strided stride=[256, 8, 1]
#     observed backend output: [32, 8, 8]:float32/strided stride=[64, 8, 1]
# V02 source(s): alphagenome_pytorch_community
#     observed backend operator: aten.bmm.default
#     task API: torch.bmm
#     input:  [32, 4, 128]:float32/strided stride=[128, 4096, 1]; [32, 128, 8]:float32/strided stride=[128, 1, 4096]
#     observed backend output: [32, 4, 8]:float32/strided stride=[32, 8, 1]
# V03 source(s): biot5_plus_base
#     observed backend operator: aten.bmm.default
#     task API: torch.bmm
#     input:  [12, 32, 64]:float32/strided stride=[64, 768, 1]; [12, 64, 32]:float32/strided stride=[64, 1, 768]
#     observed backend output: [12, 32, 32]:float32/strided stride=[1024, 32, 1]
# V04 source(s): borzoi_micro
#     observed backend operator: aten.bmm.default
#     task API: torch.bmm
#     input:  [8, 4096, 4096]:float32/strided stride=[16777216, 4096, 1]; [8, 4096, 192]:float32/strided stride=[192, 1536, 1]
#     observed backend output: [8, 4096, 192]:float32/strided stride=[786432, 192, 1]
# V05 source(s): diffdock_v1_1_score_official
#     observed backend operator: aten.bmm.default
#     task API: torch.bmm
#     input:  [48, 3, 10]:float32/strided stride=[118, 1, 3]; [48, 10, 10]:float32/strided stride=[4164, 10, 1]
#     observed backend output: [48, 3, 10]:float32/strided stride=[30, 10, 1]
# V06 source(s): dnabert2_117m
#     observed backend operator: aten.bmm.default
#     task API: torch.bmm
#     input:  [12, 128, 128]:float32/strided stride=[16384, 128, 1]; [12, 128, 64]:float32/strided stride=[64, 2304, 1]
#     observed backend output: [12, 128, 64]:float32/strided stride=[8192, 64, 1]
# V07 source(s): drugban_vanilla
#     observed backend operator: aten.bmm.default
#     task API: torch.bmm
#     input:  [2, 290, 1185]:float32/strided stride=[687300, 1, 580]; [2, 1185, 768]:float32/strided stride=[910080, 768, 1]
#     observed backend output: [2, 290, 768]:float32/strided stride=[222720, 768, 1]
# V08 source(s): enformer_official
#     observed backend operator: aten.bmm.default
#     task API: torch.bmm
#     input:  [8, 1536, 1536]:float32/strided stride=[2359296, 1536, 1]; [8, 1536, 192]:float32/strided stride=[192, 1536, 1]
#     observed backend output: [8, 1536, 192]:float32/strided stride=[294912, 192, 1]
# V09 source(s): esm2_t6_8m
#     observed backend operator: aten.bmm.default
#     task API: torch.bmm
#     input:  [40, 128, 128]:float32/strided stride=[16384, 128, 1]; [40, 128, 16]:float32/strided stride=[16, 640, 1]
#     observed backend output: [40, 128, 16]:float32/strided stride=[2048, 16, 1]
# V10 source(s): esm3_sm_open_v1
#     observed backend operator: aten.bmm.default
#     task API: torch.bmm
#     input:  [256, 16, 16]:float32/strided stride=[256, 16, 1]; [256, 16, 3]:float32/strided stride=[1, 2304, 768]
#     observed backend output: [256, 16, 3]:float32/strided stride=[48, 3, 1]
# V11 source(s): geneformer_v1_10m
#     observed backend operator: aten.bmm.default
#     task API: torch.bmm
#     input:  [8, 256, 256]:float32/strided stride=[65536, 256, 1]; [8, 256, 64]:float32/strided stride=[16384, 64, 1]
#     observed backend output: [8, 256, 64]:float32/strided stride=[16384, 64, 1]
# V12 source(s): generna_medium_pretraining
#     observed backend operator: aten.bmm.default
#     task API: torch.bmm
#     input:  [16, 128, 128]:float32/strided stride=[16384, 128, 1]; [16, 128, 64]:float32/strided stride=[64, 3072, 1]
#     observed backend output: [16, 128, 64]:float32/strided stride=[8192, 64, 1]
# V13 source(s): gp_molformer_uniq
#     observed backend operator: aten.bmm.default
#     task API: torch.bmm
#     input:  [24, 128, 64]:float32/strided stride=[8192, 64, 1]; [24, 64, 32]:float32/strided stride=[0, 32, 1]
#     observed backend output: [24, 128, 32]:float32/strided stride=[4096, 32, 1]
# V14 source(s): isoformer_official, rna_fm_t12
#     observed backend operator: aten.bmm.default
#     task API: torch.bmm
#     input:  [20, 64, 64]:float32/strided stride=[4096, 64, 1]; [20, 64, 32]:float32/strided stride=[32, 640, 1]
#     observed backend output: [20, 64, 32]:float32/strided stride=[2048, 32, 1]
# V15 source(s): lucaone_gplm
#     observed backend operator: aten.bmm.default
#     task API: torch.bmm
#     input:  [40, 16, 64]:float32/strided stride=[64, 2560, 1]; [40, 64, 16]:float32/strided stride=[64, 1, 2560]
#     observed backend output: [40, 16, 16]:float32/strided stride=[256, 16, 1]
# V16 source(s): mace_multireference_official
#     observed backend operator: aten.bmm.default
#     task API: torch.bmm
#     input:  [96, 4, 32]:float64/strided stride=[128, 32, 1]; [96, 32, 256]:float64/strided stride=[8192, 256, 1]
#     observed backend output: [96, 4, 256]:float64/strided stride=[1024, 256, 1]
# V17 source(s): marsgt_hgt
#     observed backend operator: aten.bmm.default
#     task API: torch.bmm
#     input:  [4, 128, 16]:float32/strided stride=[16, 64, 1]; [4, 16, 16]:float32/strided stride=[256, 16, 1]
#     observed backend output: [4, 128, 16]:float32/strided stride=[2048, 16, 1]
# V18 source(s): molformer_pubchem_light
#     observed backend operator: aten.bmm.default
#     task API: torch.bmm
#     input:  [24, 32, 128]:float32/strided stride=[4096, 128, 1]; [24, 128, 64]:float32/strided stride=[8192, 64, 1]
#     observed backend output: [24, 32, 64]:float32/strided stride=[2048, 64, 1]
# V19 source(s): molgpt_moses_unconditional
#     observed backend operator: aten.bmm.default
#     task API: torch.bmm
#     input:  [32, 54, 54]:float32/strided stride=[2916, 54, 1]; [32, 54, 32]:float32/strided stride=[1728, 32, 1]
#     observed backend output: [32, 54, 32]:float32/strided stride=[1728, 32, 1]
# V20 source(s): molt5_small
#     observed backend operator: aten.bmm.default
#     task API: torch.bmm
#     input:  [8, 64, 64]:float32/strided stride=[4096, 64, 1]; [8, 64, 64]:float32/strided stride=[64, 512, 1]
#     observed backend output: [8, 64, 64]:float32/strided stride=[4096, 64, 1]
# V21 source(s): msa_transformer_t12_100m, rna_msm_t10
#     observed backend operator: aten.bmm.default
#     task API: torch.bmm
#     input:  [768, 8, 64]:float32/strided stride=[512, 64, 1]; [768, 64, 8]:float32/strided stride=[512, 8, 1]
#     observed backend output: [768, 8, 8]:float32/strided stride=[64, 8, 1]
# V22 source(s): nucleotide_transformer_v2_50m
#     observed backend operator: aten.bmm.default
#     task API: torch.bmm
#     input:  [16, 128, 128]:float32/strided stride=[16384, 128, 1]; [16, 128, 32]:float32/strided stride=[32, 512, 1]
#     observed backend output: [16, 128, 32]:float32/strided stride=[4096, 32, 1]
# V23 source(s): ontoprotein_protbert_mlm, progen2_small
#     observed backend operator: aten.bmm.default
#     task API: torch.bmm
#     input:  [16, 64, 64]:float32/strided stride=[64, 1024, 1]; [16, 64, 64]:float32/strided stride=[64, 1, 1024]
#     observed backend output: [16, 64, 64]:float32/strided stride=[4096, 64, 1]
# V24 source(s): openfold_model_1
#     observed backend operator: aten.bmm.default
#     task API: torch.bmm
#     input:  [64, 16, 32]:float32/strided stride=[512, 32, 1]; [64, 32, 16]:float32/strided stride=[512, 16, 1]
#     observed backend output: [64, 16, 16]:float32/strided stride=[256, 16, 1]
# V25 source(s): proteinmpnn_v_48_020
#     observed backend operator: aten.bmm.default
#     task API: torch.bmm
#     input:  [1, 96, 96]:float32/strided stride=[96, 1, 96]; [1, 96, 96]:float32/strided stride=[9216, 96, 1]
#     observed backend output: [1, 96, 96]:float32/strided stride=[9216, 96, 1]
# V26 source(s): rhodesign_ss_official
#     observed backend operator: aten.bmm.default
#     task API: torch.bmm
#     input:  [4, 17, 128]:float32/strided stride=[128, 512, 1]; [4, 128, 16]:float32/strided stride=[128, 1, 512]
#     observed backend output: [4, 17, 16]:float32/strided stride=[272, 16, 1]
# V27 source(s): rhofold_plus_official
#     observed backend operator: aten.bmm.default
#     task API: torch.bmm
#     input:  [128, 32, 32]:float32/strided stride=[1024, 32, 1]; [128, 32, 32]:float32/strided stride=[1024, 32, 1]
#     observed backend output: [128, 32, 32]:float32/strided stride=[1024, 32, 1]
# V28 source(s): rinalmo_micro
#     observed backend operator: aten.bmm.default
#     task API: torch.bmm
#     input:  [20, 128, 128]:float32/strided stride=[16384, 128, 1]; [20, 128, 24]:float32/strided stride=[24, 480, 1]
#     observed backend output: [20, 128, 24]:float32/strided stride=[3072, 24, 1]
# V29 source(s): scfoundation_mae_autobin
#     observed backend operator: aten.bmm.default
#     task API: torch.bmm
#     input:  [8, 512, 64]:float32/strided stride=[64, 512, 1]; [8, 64, 266]:float32/strided stride=[0, 1, 64]
#     observed backend output: [8, 512, 266]:float32/strided stride=[136192, 266, 1]
# V30 source(s): scgpt_finetune_integration
#     observed backend operator: aten.bmm.default
#     task API: torch.bmm
#     input:  [2, 128, 256]:float32/strided stride=[32768, 256, 1]; [2, 256, 1]:float32/strided stride=[256, 1, 1]
#     observed backend output: [2, 128, 1]:float32/strided stride=[128, 1, 1]
# V31 source(s): scmvp_multiview_attention
#     observed backend operator: aten.bmm.default
#     task API: torch.bmm
#     input:  [32, 16, 16]:float32/strided stride=[256, 16, 1]; [32, 16, 1]:float32/strided stride=[16, 1, 1]
#     observed backend output: [32, 16, 1]:float32/strided stride=[16, 1, 1]
# V32 source(s): splicebert_510nt
#     observed backend operator: aten.bmm.default
#     task API: torch.bmm
#     input:  [32, 128, 128]:float32/strided stride=[16384, 128, 1]; [32, 128, 32]:float32/strided stride=[4096, 32, 1]
#     observed backend output: [32, 128, 32]:float32/strided stride=[4096, 32, 1]
# V33 source(s): unimol_molecule_base
#     observed backend operator: aten.bmm.default
#     task API: torch.bmm
#     input:  [128, 64, 64]:float32/strided stride=[4096, 64, 1]; [128, 64, 8]:float32/strided stride=[512, 8, 1]
#     observed backend output: [128, 64, 8]:float32/strided stride=[512, 8, 1]

import torch


class Model(torch.nn.Module):
    def forward(self, *args):
        return torch.bmm(*args)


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
        _make_tensor([8, 4096, 4096], 'float32', [16777216, 4096, 1]),
        _make_tensor([8, 4096, 192], 'float32', [192, 1536, 1]),
    ]
