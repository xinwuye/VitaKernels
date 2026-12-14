# VitaKernels operator: 001_AddMM
# Representative model signatures; see THIRD_PARTY.md for source projects.
# V01 source(s): alphafold3_pytorch_reference
#     observed backend operator: aten.addmm.default
#     task API: torch.addmm
#     input:  [128]:float32/strided stride=[1]; [64, 128]:float32/strided stride=[128, 1]; [128, 128]:float32/strided stride=[1, 128]
#     observed backend output: [64, 128]:float32/strided stride=[128, 1]
# V02 source(s): alphagenome_pytorch_community
#     observed backend operator: aten.addmm.default
#     task API: torch.addmm
#     input:  [1536]:float32/strided stride=[1]; [64, 3072]:float32/strided stride=[3072, 1]; [3072, 1536]:float32/strided stride=[1, 3072]
#     observed backend output: [64, 1536]:float32/strided stride=[1536, 1]
# V03 source(s): boltz1_full_official
#     observed backend operator: aten.addmm.default
#     task API: torch.addmm
#     input:  [768]:float32/strided stride=[1]; [8, 768]:float32/strided stride=[768, 1]; [768, 768]:float32/strided stride=[1, 768]
#     observed backend output: [8, 768]:float32/strided stride=[768, 1]
# V04 source(s): borzoi_micro
#     observed backend operator: aten.addmm.default
#     task API: torch.addmm
#     input:  [1536]:float32/strided stride=[1]; [4096, 3072]:float32/strided stride=[3072, 1]; [3072, 1536]:float32/strided stride=[1, 3072]
#     observed backend output: [4096, 1536]:float32/strided stride=[1536, 1]
# V05 source(s): caduceus_lm_d128_n2
#     observed backend operator: aten.addmm.default
#     task API: torch.addmm
#     input:  [256]:float32/strided stride=[1]; [512, 8]:float32/strided stride=[40, 1]; [8, 256]:float32/strided stride=[1, 8]
#     observed backend output: [512, 256]:float32/strided stride=[256, 1]
# V06 source(s): deepseed_cgan_ecoli_mpra_3_laco
#     observed backend operator: aten.addmm.default
#     task API: torch.addmm
#     input:  [1]:float32/strided stride=[1]; [2, 84480]:float32/strided stride=[84480, 1]; [84480, 1]:float32/strided stride=[1, 84480]
#     observed backend output: [2, 1]:float32/strided stride=[1, 1]
# V07 source(s): diffdock_v1_1_score_official
#     observed backend operator: aten.addmm.default
#     task API: torch.addmm
#     input:  [4164]:float32/strided stride=[1]; [48, 144]:float32/strided stride=[144, 1]; [144, 4164]:float32/strided stride=[1, 144]
#     observed backend output: [48, 4164]:float32/strided stride=[4164, 1]
# V08 source(s): dnabert2_117m
#     observed backend operator: aten.addmm.default
#     task API: torch.addmm
#     input:  [768]:float32/strided stride=[1]; [128, 768]:float32/strided stride=[768, 1]; [768, 768]:float32/strided stride=[1, 768]
#     observed backend output: [128, 768]:float32/strided stride=[768, 1]
# V09 source(s): drugban_vanilla
#     observed backend operator: aten.addmm.default
#     task API: torch.addmm
#     input:  [128]:float32/strided stride=[1]; [580, 128]:float32/strided stride=[128, 1]; [128, 128]:float32/strided stride=[1, 128]
#     observed backend output: [580, 128]:float32/strided stride=[128, 1]
# V10 source(s): enformer_official
#     observed backend operator: aten.addmm.default
#     task API: torch.addmm
#     input:  [1536]:float32/strided stride=[1]; [1536, 3072]:float32/strided stride=[3072, 1]; [3072, 1536]:float32/strided stride=[1, 3072]
#     observed backend output: [1536, 1536]:float32/strided stride=[1536, 1]
# V11 source(s): esm2_t6_8m
#     observed backend operator: aten.addmm.default
#     task API: torch.addmm
#     input:  [320]:float32/strided stride=[1]; [256, 320]:float32/strided stride=[320, 1]; [320, 320]:float32/strided stride=[1, 320]
#     observed backend output: [256, 320]:float32/strided stride=[320, 1]
# V12 source(s): esm3_sm_open_v1
#     observed backend operator: aten.addmm.default
#     task API: torch.addmm
#     input:  [1536]:float32/strided stride=[1]; [16, 1536]:float32/strided stride=[1536, 1]; [1536, 1536]:float32/strided stride=[1, 1536]
#     observed backend output: [16, 1536]:float32/strided stride=[1536, 1]
# V13 source(s): evo1_8k_base_official
#     observed backend operator: aten.addmm.default
#     task API: torch.addmm
#     input:  [12288]:bfloat16/strided stride=[1]; [256, 4096]:bfloat16/strided stride=[4096, 1]; [4096, 12288]:bfloat16/strided stride=[1, 4096]
#     observed backend output: [256, 12288]:bfloat16/strided stride=[12288, 1]
# V14 source(s): geneformer_v1_10m
#     observed backend operator: aten.addmm.default
#     task API: torch.addmm
#     input:  [256]:float32/strided stride=[1]; [512, 256]:float32/strided stride=[256, 1]; [256, 256]:float32/strided stride=[1, 256]
#     observed backend output: [512, 256]:float32/strided stride=[256, 1]
# V15 source(s): glue_scglue_default
#     observed backend operator: aten.addmm.default
#     task API: torch.addmm
#     input:  [50]:float32/strided stride=[1]; [4, 256]:float32/strided stride=[256, 1]; [256, 50]:float32/strided stride=[1, 256]
#     observed backend output: [4, 50]:float32/strided stride=[50, 1]
# V16 source(s): gp_molformer_uniq, molformer_pubchem_light
#     observed backend operator: aten.addmm.default
#     task API: torch.addmm
#     input:  [768]:float32/strided stride=[1]; [256, 768]:float32/strided stride=[768, 1]; [768, 768]:float32/strided stride=[1, 768]
#     observed backend output: [256, 768]:float32/strided stride=[768, 1]
# V17 source(s): hyenadna_tiny_1k_d256
#     observed backend operator: aten.addmm.default
#     task API: torch.addmm
#     input:  [64]:float32/strided stride=[1]; [256, 64]:float32/strided stride=[64, 1]; [64, 64]:float32/strided stride=[1, 64]
#     observed backend output: [256, 64]:float32/strided stride=[64, 1]
# V18 source(s): isoformer_official, rna_fm_t12
#     observed backend operator: aten.addmm.default
#     task API: torch.addmm
#     input:  [640]:float32/strided stride=[1]; [64, 640]:float32/strided stride=[640, 1]; [640, 640]:float32/strided stride=[1, 640]
#     observed backend output: [64, 640]:float32/strided stride=[640, 1]
# V19 source(s): kpgt_base
#     observed backend operator: aten.addmm.default
#     task API: torch.addmm
#     input:  [768]:float32/strided stride=[1]; [18, 768]:float32/strided stride=[768, 1]; [768, 768]:float32/strided stride=[1, 768]
#     observed backend output: [18, 768]:float32/strided stride=[768, 1]
# V20 source(s): lucaone_gplm
#     observed backend operator: aten.addmm.default
#     task API: torch.addmm
#     input:  [2560]:float32/strided stride=[1]; [16, 2560]:float32/strided stride=[2560, 1]; [2560, 2560]:float32/strided stride=[1, 2560]
#     observed backend output: [16, 2560]:float32/strided stride=[2560, 1]
# V21 source(s): marsgt_hgt
#     observed backend operator: aten.addmm.default
#     task API: torch.addmm
#     input:  [64]:float32/strided stride=[1]; [128, 64]:float32/strided stride=[64, 1]; [64, 64]:float32/strided stride=[1, 64]
#     observed backend output: [128, 64]:float32/strided stride=[64, 1]
# V22 source(s): molebert_gin_graphpred
#     observed backend operator: aten.addmm.default
#     task API: torch.addmm
#     input:  [300]:float32/strided stride=[1]; [64, 600]:float32/strided stride=[600, 1]; [600, 300]:float32/strided stride=[1, 600]
#     observed backend output: [64, 300]:float32/strided stride=[300, 1]
# V23 source(s): molgpt_moses_unconditional
#     observed backend operator: aten.addmm.default
#     task API: torch.addmm
#     input:  [256]:float32/strided stride=[1]; [216, 256]:float32/strided stride=[256, 1]; [256, 256]:float32/strided stride=[1, 256]
#     observed backend output: [216, 256]:float32/strided stride=[256, 1]
# V24 source(s): msa_transformer_t12_100m, rna_msm_t10
#     observed backend operator: aten.addmm.default
#     task API: torch.addmm
#     input:  [768]:float32/strided stride=[1]; [512, 768]:float32/strided stride=[768, 1]; [768, 768]:float32/strided stride=[1, 768]
#     observed backend output: [512, 768]:float32/strided stride=[768, 1]
# V25 source(s): nicheformer_pretrain
#     observed backend operator: aten.addmm.default
#     task API: torch.addmm
#     input:  [20340]:float32/strided stride=[1]; [1500, 512]:float32/strided stride=[512, 1]; [512, 20340]:float32/strided stride=[1, 512]
#     observed backend output: [1500, 20340]:float32/strided stride=[20340, 1]
# V26 source(s): nucleotide_transformer_v2_50m, unimol_molecule_base
#     observed backend operator: aten.addmm.default
#     task API: torch.addmm
#     input:  [512]:float32/strided stride=[1]; [128, 512]:float32/strided stride=[512, 1]; [512, 512]:float32/strided stride=[1, 512]
#     observed backend output: [128, 512]:float32/strided stride=[512, 1]
# V27 source(s): ontoprotein_protbert_mlm
#     observed backend operator: aten.addmm.default
#     task API: torch.addmm
#     input:  [1024]:float32/strided stride=[1]; [64, 1024]:float32/strided stride=[1024, 1]; [1024, 1024]:float32/strided stride=[1, 1024]
#     observed backend output: [64, 1024]:float32/strided stride=[1024, 1]
# V28 source(s): openfold_model_1
#     observed backend operator: aten.addmm.default
#     task API: torch.addmm
#     input:  [128]:float32/strided stride=[1]; [128, 128]:float32/strided stride=[128, 1]; [128, 128]:float32/strided stride=[1, 128]
#     observed backend output: [128, 128]:float32/strided stride=[128, 1]
# V29 source(s): pocket2mol_vn_official
#     observed backend operator: aten.addmm.default
#     task API: torch.addmm
#     input:  [64]:float32/strided stride=[1]; [10, 256]:float32/strided stride=[256, 1]; [256, 64]:float32/strided stride=[1, 256]
#     observed backend output: [10, 64]:float32/strided stride=[64, 1]
# V30 source(s): progen2_small
#     observed backend operator: aten.addmm.default
#     task API: torch.addmm
#     input:  [1024]:float32/strided stride=[1]; [64, 4096]:float32/strided stride=[4096, 1]; [4096, 1024]:float32/strided stride=[1, 4096]
#     observed backend output: [64, 1024]:float32/strided stride=[1024, 1]
# V31 source(s): proteinmpnn_v_48_020
#     observed backend operator: aten.addmm.default
#     task API: torch.addmm
#     input:  [128]:float32/strided stride=[1]; [4608, 128]:float32/strided stride=[128, 1]; [128, 128]:float32/strided stride=[1, 128]
#     observed backend output: [4608, 128]:float32/strided stride=[128, 1]
# V32 source(s): rfamgen_rf00234_cmvae
#     observed backend operator: aten.addmm.default
#     task API: torch.addmm
#     input:  [16]:float32/strided stride=[1]; [2, 128]:float32/strided stride=[128, 1]; [128, 16]:float32/strided stride=[1, 128]
#     observed backend output: [2, 16]:float32/strided stride=[16, 1]
# V33 source(s): rhodesign_ss_official
#     observed backend operator: aten.addmm.default
#     task API: torch.addmm
#     input:  [512]:float32/strided stride=[1]; [17, 512]:float32/strided stride=[512, 1]; [512, 512]:float32/strided stride=[1, 512]
#     observed backend output: [17, 512]:float32/strided stride=[512, 1]
# V34 source(s): rhofold_plus_official
#     observed backend operator: aten.addmm.default
#     task API: torch.addmm
#     input:  [128]:float32/strided stride=[1]; [1024, 128]:float32/strided stride=[128, 1]; [128, 128]:float32/strided stride=[1, 128]
#     observed backend output: [1024, 128]:float32/strided stride=[128, 1]
# V35 source(s): rinalmo_micro
#     observed backend operator: aten.addmm.default
#     task API: torch.addmm
#     input:  [1280]:float32/strided stride=[1]; [128, 480]:float32/strided stride=[480, 1]; [480, 1280]:float32/strided stride=[1, 480]
#     observed backend output: [128, 1280]:float32/strided stride=[1280, 1]
# V36 source(s): scbutterfly_b_rna_atac, scmvp_multiview_attention
#     observed backend operator: aten.addmm.default
#     task API: torch.addmm
#     input:  [128]:float32/strided stride=[1]; [4, 128]:float32/strided stride=[128, 1]; [128, 128]:float32/strided stride=[1, 128]
#     observed backend output: [4, 128]:float32/strided stride=[128, 1]
# V37 source(s): scfoundation_mae_autobin
#     observed backend operator: aten.addmm.default
#     task API: torch.addmm
#     input:  [512]:float32/strided stride=[1]; [512, 512]:float32/strided stride=[512, 1]; [512, 512]:float32/strided stride=[1, 512]
#     observed backend output: [512, 512]:float32/strided stride=[512, 1]
# V38 source(s): scgpt_finetune_integration
#     observed backend operator: aten.addmm.default
#     task API: torch.addmm
#     input:  [128]:float32/strided stride=[1]; [256, 128]:float32/strided stride=[128, 1]; [128, 128]:float32/strided stride=[1, 128]
#     observed backend output: [256, 128]:float32/strided stride=[128, 1]
# V39 source(s): scprotein_stage2_gcn
#     observed backend operator: aten.addmm.default
#     task API: torch.addmm
#     input:  [256]:float32/strided stride=[1]; [256, 400]:float32/strided stride=[400, 1]; [400, 256]:float32/strided stride=[1, 400]
#     observed backend output: [256, 256]:float32/strided stride=[256, 1]
# V40 source(s): sigra_transimg
#     observed backend operator: aten.addmm.default
#     task API: torch.addmm
#     input:  [64]:float32/strided stride=[1]; [24, 512]:float32/strided stride=[512, 1]; [512, 64]:float32/strided stride=[1, 512]
#     observed backend output: [24, 64]:float32/strided stride=[64, 1]
# V41 source(s): splicebert_510nt
#     observed backend operator: aten.addmm.default
#     task API: torch.addmm
#     input:  [512]:float32/strided stride=[1]; [256, 512]:float32/strided stride=[512, 1]; [512, 512]:float32/strided stride=[1, 512]
#     observed backend output: [256, 512]:float32/strided stride=[512, 1]
# V42 source(s): torchmd_net_et_qm9
#     observed backend operator: aten.addmm.default
#     task API: torch.addmm
#     input:  [768]:float32/strided stride=[1]; [48, 256]:float32/strided stride=[256, 1]; [256, 768]:float32/strided stride=[1, 256]
#     observed backend output: [48, 768]:float32/strided stride=[768, 1]
# V43 source(s): uce_4layer
#     observed backend operator: aten.addmm.default
#     task API: torch.addmm
#     input:  [1280]:float32/strided stride=[1]; [256, 1280]:float32/strided stride=[1280, 1]; [1280, 1280]:float32/strided stride=[1, 1280]
#     observed backend output: [256, 1280]:float32/strided stride=[1280, 1]

import torch


class Model(torch.nn.Module):
    def forward(self, *args):
        return torch.addmm(*args)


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
        _make_tensor([128], 'float32', [1]),
        _make_tensor([1024, 128], 'float32', [128, 1]),
        _make_tensor([128, 128], 'float32', [1, 128]),
    ]
