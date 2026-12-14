# VitaKernels operator: 003_MM
# Representative model signatures; see THIRD_PARTY.md for source projects.
# V01 source(s): alphafold3_pytorch_reference, boltz1_full_official
#     observed backend operator: aten.mm.default
#     task API: torch.mm
#     input:  [64, 128]:float32/strided stride=[128, 1]; [128, 128]:float32/strided stride=[1, 128]
#     observed backend output: [64, 128]:float32/strided stride=[128, 1]
# V02 source(s): alphagenome_pytorch_community
#     observed backend operator: aten.mm.default
#     task API: torch.mm
#     input:  [4, 1536]:float32/strided stride=[1, 4]; [1536, 4096]:float32/strided stride=[1, 1536]
#     observed backend output: [4, 4096]:float32/strided stride=[4096, 1]
# V03 source(s): biot5_plus_base
#     observed backend operator: aten.mm.default
#     task API: torch.mm
#     input:  [32, 768]:float32/strided stride=[768, 1]; [768, 768]:float32/strided stride=[1, 768]
#     observed backend output: [32, 768]:float32/strided stride=[768, 1]
# V04 source(s): borzoi_micro
#     observed backend operator: aten.mm.default
#     task API: torch.mm
#     input:  [4096, 1536]:float32/strided stride=[1536, 1]; [1536, 512]:float32/strided stride=[1, 1536]
#     observed backend output: [4096, 512]:float32/strided stride=[512, 1]
# V05 source(s): caduceus_lm_d128_n2
#     observed backend operator: aten.mm.default
#     task API: torch.mm
#     input:  [512, 256]:float32/strided stride=[256, 1]; [256, 128]:float32/strided stride=[1, 256]
#     observed backend output: [512, 128]:float32/strided stride=[128, 1]
# V06 source(s): diffdock_v1_1_score_official
#     observed backend operator: aten.mm.default
#     task API: torch.mm
#     input:  [48, 5]:float32/strided stride=[5, 1]; [5, 9]:float32/strided stride=[9, 1]
#     observed backend output: [48, 9]:float32/strided stride=[9, 1]
# V07 source(s): dnabert2_117m
#     observed backend operator: aten.mm.default
#     task API: torch.mm
#     input:  [128, 768]:float32/strided stride=[768, 1]; [768, 6144]:float32/strided stride=[1, 768]
#     observed backend output: [128, 6144]:float32/strided stride=[6144, 1]
# V08 source(s): drugban_vanilla
#     observed backend operator: aten.mm.default
#     task API: torch.mm
#     input:  [580, 1736]:float32/strided stride=[1, 580]; [1736, 128]:float32/strided stride=[128, 1]
#     observed backend output: [580, 128]:float32/strided stride=[128, 1]
# V09 source(s): enformer_official
#     observed backend operator: aten.mm.default
#     task API: torch.mm
#     input:  [1536, 1536]:float32/strided stride=[1536, 1]; [1536, 512]:float32/strided stride=[1, 1536]
#     observed backend output: [1536, 512]:float32/strided stride=[512, 1]
# V10 source(s): esm2_t6_8m
#     observed backend operator: aten.mm.default
#     task API: torch.mm
#     input:  [256, 320]:float32/strided stride=[320, 1]; [320, 320]:float32/strided stride=[1, 320]
#     observed backend output: [256, 320]:float32/strided stride=[320, 1]
# V11 source(s): esm3_sm_open_v1
#     observed backend operator: aten.mm.default
#     task API: torch.mm
#     input:  [16, 1536]:float32/strided stride=[1536, 1]; [1536, 8192]:float32/strided stride=[1, 1536]
#     observed backend output: [16, 8192]:float32/strided stride=[8192, 1]
# V12 source(s): evo1_8k_base_official
#     observed backend operator: aten.mm.default
#     task API: torch.mm
#     input:  [256, 4096]:bfloat16/strided stride=[4096, 1]; [4096, 10928]:bfloat16/strided stride=[1, 4096]
#     observed backend output: [256, 10928]:bfloat16/strided stride=[10928, 1]
# V13 source(s): geneformer_v1_10m
#     observed backend operator: aten.mm.default
#     task API: torch.mm
#     input:  [512, 256]:float32/strided stride=[256, 1]; [256, 25426]:float32/strided stride=[1, 256]
#     observed backend output: [512, 25426]:float32/strided stride=[25426, 1]
# V14 source(s): generna_medium_pretraining
#     observed backend operator: aten.mm.default
#     task API: torch.mm
#     input:  [128, 1024]:float32/strided stride=[1024, 1]; [1024, 1024]:float32/strided stride=[1, 1024]
#     observed backend output: [128, 1024]:float32/strided stride=[1024, 1]
# V15 source(s): glue_scglue_default
#     observed backend operator: aten.mm.default
#     task API: torch.mm
#     input:  [56, 112]:float32/strided stride=[1, 56]; [112, 50]:float32/strided stride=[50, 1]
#     observed backend output: [56, 50]:float32/strided stride=[50, 1]
# V16 source(s): gp_molformer_uniq
#     observed backend operator: aten.mm.default
#     task API: torch.mm
#     input:  [256, 768]:float32/strided stride=[768, 1]; [768, 2362]:float32/strided stride=[1, 768]
#     observed backend output: [256, 2362]:float32/strided stride=[2362, 1]
# V17 source(s): hyenadna_tiny_1k_d256
#     observed backend operator: aten.mm.default
#     task API: torch.mm
#     input:  [512, 256]:float32/strided stride=[256, 1]; [256, 256]:float32/strided stride=[1, 256]
#     observed backend output: [512, 256]:float32/strided stride=[256, 1]
# V18 source(s): isoformer_official
#     observed backend operator: aten.mm.default
#     task API: torch.mm
#     input:  [64, 768]:float32/strided stride=[768, 1]; [768, 6144]:float32/strided stride=[1, 768]
#     observed backend output: [64, 6144]:float32/strided stride=[6144, 1]
# V19 source(s): kpgt_base
#     observed backend operator: aten.mm.default
#     task API: torch.mm
#     input:  [18, 68]:float32/strided stride=[1, 18]; [68, 768]:float32/strided stride=[768, 1]
#     observed backend output: [18, 768]:float32/strided stride=[768, 1]
# V20 source(s): mace_multireference_official
#     observed backend operator: aten.mm.default
#     task API: torch.mm
#     input:  [4, 96]:float64/strided stride=[96, 1]; [96, 96]:float64/strided stride=[96, 1]
#     observed backend output: [4, 96]:float64/strided stride=[96, 1]
# V21 source(s): marsgt_hgt
#     observed backend operator: aten.mm.default
#     task API: torch.mm
#     input:  [36, 448]:float32/strided stride=[1, 36]; [448, 64]:float32/strided stride=[64, 1]
#     observed backend output: [36, 64]:float32/strided stride=[64, 1]
# V22 source(s): molebert_gin_graphpred
#     observed backend operator: aten.mm.default
#     task API: torch.mm
#     input:  [64, 192]:float32/strided stride=[1, 64]; [192, 300]:float32/strided stride=[300, 1]
#     observed backend output: [64, 300]:float32/strided stride=[300, 1]
# V23 source(s): molformer_pubchem_light
#     observed backend operator: aten.mm.default
#     task API: torch.mm
#     input:  [3072, 64]:float32/strided stride=[64, 1]; [64, 32]:float32/strided stride=[32, 1]
#     observed backend output: [3072, 32]:float32/strided stride=[32, 1]
# V24 source(s): molgpt_moses_unconditional
#     observed backend operator: aten.mm.default
#     task API: torch.mm
#     input:  [216, 256]:float32/strided stride=[256, 1]; [256, 26]:float32/strided stride=[1, 256]
#     observed backend output: [216, 26]:float32/strided stride=[26, 1]
# V25 source(s): molt5_small
#     observed backend operator: aten.mm.default
#     task API: torch.mm
#     input:  [64, 512]:float32/strided stride=[512, 1]; [512, 512]:float32/strided stride=[1, 512]
#     observed backend output: [64, 512]:float32/strided stride=[512, 1]
# V26 source(s): msa_transformer_t12_100m
#     observed backend operator: aten.mm.default
#     task API: torch.mm
#     input:  [512, 768]:float32/strided stride=[768, 1]; [768, 33]:float32/strided stride=[1, 768]
#     observed backend output: [512, 33]:float32/strided stride=[33, 1]
# V27 source(s): nucleotide_transformer_v2_50m
#     observed backend operator: aten.mm.default
#     task API: torch.mm
#     input:  [128, 512]:float32/strided stride=[512, 1]; [512, 4096]:float32/strided stride=[1, 512]
#     observed backend output: [128, 4096]:float32/strided stride=[4096, 1]
# V28 source(s): ontoprotein_protbert_mlm
#     observed backend operator: aten.mm.default
#     task API: torch.mm
#     input:  [64, 1024]:float32/strided stride=[1024, 1]; [1024, 30]:float32/strided stride=[1, 1024]
#     observed backend output: [64, 30]:float32/strided stride=[30, 1]
# V29 source(s): openfold_model_1
#     observed backend operator: aten.mm.default
#     task API: torch.mm
#     input:  [256, 128]:float32/strided stride=[128, 1]; [128, 128]:float32/strided stride=[1, 128]
#     observed backend output: [256, 128]:float32/strided stride=[128, 1]
# V30 source(s): pocket2mol_vn_official
#     observed backend operator: aten.mm.default
#     task API: torch.mm
#     input:  [30, 64]:float32/strided stride=[64, 1]; [64, 64]:float32/strided stride=[1, 64]
#     observed backend output: [30, 64]:float32/strided stride=[64, 1]
# V31 source(s): progen2_small
#     observed backend operator: aten.mm.default
#     task API: torch.mm
#     input:  [64, 1024]:float32/strided stride=[1024, 1]; [1024, 3072]:float32/strided stride=[1, 1024]
#     observed backend output: [64, 3072]:float32/strided stride=[3072, 1]
# V32 source(s): proteinmpnn_v_48_020
#     observed backend operator: aten.mm.default
#     task API: torch.mm
#     input:  [4608, 416]:float32/strided stride=[416, 1]; [416, 128]:float32/strided stride=[1, 416]
#     observed backend output: [4608, 128]:float32/strided stride=[128, 1]
# V33 source(s): rhodesign_ss_official
#     observed backend operator: aten.mm.default
#     task API: torch.mm
#     input:  [720, 256]:float32/strided stride=[256, 1]; [256, 256]:float32/strided stride=[1, 256]
#     observed backend output: [720, 256]:float32/strided stride=[256, 1]
# V34 source(s): rhofold_plus_official
#     observed backend operator: aten.mm.default
#     task API: torch.mm
#     input:  [4096, 256]:float32/strided stride=[256, 1]; [256, 256]:float32/strided stride=[1, 256]
#     observed backend output: [4096, 256]:float32/strided stride=[256, 1]
# V35 source(s): rinalmo_micro
#     observed backend operator: aten.mm.default
#     task API: torch.mm
#     input:  [128, 480]:float32/strided stride=[480, 1]; [480, 480]:float32/strided stride=[1, 480]
#     observed backend output: [128, 480]:float32/strided stride=[480, 1]
# V36 source(s): rna_fm_t12
#     observed backend operator: aten.mm.default
#     task API: torch.mm
#     input:  [64, 640]:float32/strided stride=[640, 1]; [640, 25]:float32/strided stride=[1, 640]
#     observed backend output: [64, 25]:float32/strided stride=[25, 1]
# V37 source(s): rna_msm_t10
#     observed backend operator: aten.mm.default
#     task API: torch.mm
#     input:  [512, 768]:float32/strided stride=[768, 1]; [768, 12]:float32/strided stride=[1, 768]
#     observed backend output: [512, 12]:float32/strided stride=[12, 1]
# V38 source(s): scfoundation_mae_autobin
#     observed backend operator: aten.mm.default
#     task API: torch.mm
#     input:  [512, 100]:float32/strided stride=[100, 1]; [100, 768]:float32/strided stride=[768, 1]
#     observed backend output: [512, 768]:float32/strided stride=[768, 1]
# V39 source(s): scgpt_finetune_integration
#     observed backend operator: aten.mm.default
#     task API: torch.mm
#     input:  [256, 128]:float32/strided stride=[128, 1]; [128, 256]:float32/strided stride=[1, 128]
#     observed backend output: [256, 256]:float32/strided stride=[256, 1]
# V40 source(s): scprotein_stage2_gcn
#     observed backend operator: aten.mm.default
#     task API: torch.mm
#     input:  [256, 3042]:float32/strided stride=[3042, 1]; [3042, 800]:float32/strided stride=[1, 3042]
#     observed backend output: [256, 800]:float32/strided stride=[800, 1]
# V41 source(s): sigra_transimg
#     observed backend operator: aten.mm.default
#     task API: torch.mm
#     input:  [24, 144]:float32/strided stride=[1, 24]; [144, 512]:float32/strided stride=[512, 1]
#     observed backend output: [24, 512]:float32/strided stride=[512, 1]
# V42 source(s): splicebert_510nt
#     observed backend operator: aten.mm.default
#     task API: torch.mm
#     input:  [256, 512]:float32/strided stride=[512, 1]; [512, 10]:float32/strided stride=[1, 512]
#     observed backend output: [256, 10]:float32/strided stride=[10, 1]
# V43 source(s): torchmd_net_et_qm9
#     observed backend operator: aten.mm.default
#     task API: torch.mm
#     input:  [48, 384]:float32/strided stride=[1, 48]; [384, 256]:float32/strided stride=[256, 1]
#     observed backend output: [48, 256]:float32/strided stride=[256, 1]
# V44 source(s): unimol_molecule_base
#     observed backend operator: aten.mm.default
#     task API: torch.mm
#     input:  [128, 512]:float32/strided stride=[512, 1]; [512, 30]:float32/strided stride=[1, 512]
#     observed backend output: [128, 30]:float32/strided stride=[30, 1]

import torch


class Model(torch.nn.Module):
    def forward(self, *args):
        return torch.mm(*args)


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
        _make_tensor([4096, 256], 'float32', [256, 1]),
        _make_tensor([256, 256], 'float32', [1, 256]),
    ]
