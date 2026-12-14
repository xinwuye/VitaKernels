# VitaKernels operator: 018_LayerNorm
# Representative model signatures; see THIRD_PARTY.md for source projects.
# V01 source(s): alphafold3_pytorch_reference
#     source-resolved parameters: {'normalized_shape': (128,), 'eps': 1e-5, 'weight_present': True, 'bias_present': True}
#     observed backend operator: aten.native_layer_norm.default
#     task API: torch.nn.functional.layer_norm
#     input:  [1, 8, 8, 128]:float32/strided stride=[8192, 1024, 128, 1]; [128]:float32/strided stride=[1]; [128]:float32/strided stride=[1]
#     observed backend output: [1, 8, 8, 128]:float32/strided stride=[8192, 1024, 128, 1]; [1, 8, 8, 1]:float32/strided stride=[64, 8, 1, 1]; [1, 8, 8, 1]:float32/strided stride=[64, 8, 1, 1]
#     task output: normalized tensor only; backend mean and rstd are not returned
# V02 source(s): boltz1_full_official
#     source-resolved parameters: {'normalized_shape': (128,), 'eps': 1e-5, 'weight_present': True, 'bias_present': True}
#     observed backend operator: aten.native_layer_norm.default
#     task API: torch.nn.functional.layer_norm
#     input:  [1, 8, 8, 128]:float32/strided stride=[8192, 1024, 128, 1]; [128]:float32/strided stride=[1]; [128]:float32/strided stride=[1]
#     observed backend output: [1, 8, 8, 128]:float32/strided stride=[8192, 1024, 128, 1]; [1, 8, 8, 1]:float32/strided stride=[64, 8, 1, 1]; [1, 8, 8, 1]:float32/strided stride=[64, 8, 1, 1]
#     task output: normalized tensor only; backend mean and rstd are not returned
# V03 source(s): borzoi_micro
#     source-resolved parameters: {'normalized_shape': (1536,), 'eps': 1e-3, 'weight_present': True, 'bias_present': True}
#     observed backend operator: aten.native_layer_norm.default
#     task API: torch.nn.functional.layer_norm
#     input:  [1, 4096, 1536]:float32/strided stride=[6291456, 1536, 1]; [1536]:float32/strided stride=[1]; [1536]:float32/strided stride=[1]
#     observed backend output: [1, 4096, 1536]:float32/strided stride=[6291456, 1536, 1]; [1, 4096, 1]:float32/strided stride=[4096, 1, 1]; [1, 4096, 1]:float32/strided stride=[4096, 1, 1]
#     task output: normalized tensor only; backend mean and rstd are not returned
# V04 source(s): dnabert2_117m
#     source-resolved parameters: {'normalized_shape': (768,), 'eps': 1e-12, 'weight_present': True, 'bias_present': True}
#     observed backend operator: aten.native_layer_norm.default
#     task API: torch.nn.functional.layer_norm
#     input:  [1, 128, 768]:float32/strided stride=[98304, 768, 1]; [768]:float32/strided stride=[1]; [768]:float32/strided stride=[1]
#     observed backend output: [1, 128, 768]:float32/strided stride=[98304, 768, 1]; [1, 128, 1]:float32/strided stride=[128, 1, 1]; [1, 128, 1]:float32/strided stride=[128, 1, 1]
#     task output: normalized tensor only; backend mean and rstd are not returned
# V05 source(s): enformer_official
#     source-resolved parameters: {'normalized_shape': (1536,), 'eps': 1e-5, 'weight_present': True, 'bias_present': True}
#     observed backend operator: aten.native_layer_norm.default
#     task API: torch.nn.functional.layer_norm
#     input:  [1, 1536, 1536]:float32/strided stride=[2359296, 1536, 1]; [1536]:float32/strided stride=[1]; [1536]:float32/strided stride=[1]
#     observed backend output: [1, 1536, 1536]:float32/strided stride=[2359296, 1536, 1]; [1, 1536, 1]:float32/strided stride=[1536, 1, 1]; [1, 1536, 1]:float32/strided stride=[1536, 1, 1]
#     task output: normalized tensor only; backend mean and rstd are not returned
# V06 source(s): esm2_t6_8m
#     source-resolved parameters: {'normalized_shape': (320,), 'eps': 1e-5, 'weight_present': True, 'bias_present': True}
#     observed backend operator: aten.native_layer_norm.default
#     task API: torch.nn.functional.layer_norm
#     input:  [128, 2, 320]:float32/strided stride=[320, 40960, 1]; [320]:float32/strided stride=[1]; [320]:float32/strided stride=[1]
#     observed backend output: [128, 2, 320]:float32/strided stride=[640, 320, 1]; [128, 2, 1]:float32/strided stride=[2, 1, 1]; [128, 2, 1]:float32/strided stride=[2, 1, 1]
#     task output: normalized tensor only; backend mean and rstd are not returned
# V07 source(s): esm3_sm_open_v1
#     source-resolved parameters: {'normalized_shape': (1536,), 'eps': 1e-5, 'weight_present': True, 'bias_present': True}
#     observed backend operator: aten.native_layer_norm.default
#     task API: torch.nn.functional.layer_norm
#     input:  [1, 16, 1536]:float32/strided stride=[24576, 1536, 1]; [1536]:float32/strided stride=[1]; [1536]:float32/strided stride=[1]
#     observed backend output: [1, 16, 1536]:float32/strided stride=[24576, 1536, 1]; [1, 16, 1]:float32/strided stride=[16, 1, 1]; [1, 16, 1]:float32/strided stride=[16, 1, 1]
#     task output: normalized tensor only; backend mean and rstd are not returned
# V08 source(s): geneformer_v1_10m
#     source-resolved parameters: {'normalized_shape': (256,), 'eps': 1e-12, 'weight_present': True, 'bias_present': True}
#     observed backend operator: aten.native_layer_norm.default
#     task API: torch.nn.functional.layer_norm
#     input:  [2, 256, 256]:float32/strided stride=[65536, 256, 1]; [256]:float32/strided stride=[1]; [256]:float32/strided stride=[1]
#     observed backend output: [2, 256, 256]:float32/strided stride=[65536, 256, 1]; [2, 256, 1]:float32/strided stride=[256, 1, 1]; [2, 256, 1]:float32/strided stride=[256, 1, 1]
#     task output: normalized tensor only; backend mean and rstd are not returned
# V09 source(s): generna_medium_pretraining
#     observed backend operator: aten.native_layer_norm.default
#     task API: torch.nn.functional.layer_norm
#     source-resolved parameters: {'normalized_shape': (1024,), 'bias': None, 'eps': 1e-5}
#     source-resolved tensor roles: input[0] is the activation; input[1] is weight.
#     resolved case: last-axis LayerNorm with weight only; the former U is not RMSNorm.
#     input:  [1, 128, 1024]:float32/strided stride=[131072, 1024, 1]; [1024]:float32/strided stride=[1]
#     observed backend output: [1, 128, 1024]:float32/strided stride=[131072, 1024, 1]; [1, 128, 1]:float32/strided stride=[128, 1, 1]; [1, 128, 1]:float32/strided stride=[128, 1, 1]
#     task output: normalized tensor only; backend mean and rstd are not returned
# V10 source(s): gp_molformer_uniq
#     source-resolved parameters: {'normalized_shape': (768,), 'eps': 1e-12, 'weight_present': True, 'bias_present': True}
#     observed backend operator: aten.native_layer_norm.default
#     task API: torch.nn.functional.layer_norm
#     input:  [2, 128, 768]:float32/strided stride=[98304, 768, 1]; [768]:float32/strided stride=[1]; [768]:float32/strided stride=[1]
#     observed backend output: [2, 128, 768]:float32/strided stride=[98304, 768, 1]; [2, 128, 1]:float32/strided stride=[128, 1, 1]; [2, 128, 1]:float32/strided stride=[128, 1, 1]
#     task output: normalized tensor only; backend mean and rstd are not returned
# V11 source(s): hyenadna_tiny_1k_d256
#     source-resolved parameters: {'normalized_shape': (256,), 'eps': 1e-5, 'weight_present': True, 'bias_present': True}
#     observed backend operator: aten.native_layer_norm.default
#     task API: torch.nn.functional.layer_norm
#     input:  [2, 256, 256]:float32/strided stride=[65536, 256, 1]; [256]:float32/strided stride=[1]; [256]:float32/strided stride=[1]
#     observed backend output: [2, 256, 256]:float32/strided stride=[65536, 256, 1]; [2, 256, 1]:float32/strided stride=[256, 1, 1]; [2, 256, 1]:float32/strided stride=[256, 1, 1]
#     task output: normalized tensor only; backend mean and rstd are not returned
# V12 source(s): isoformer_official
#     source-resolved parameters: {'normalized_shape': (640,), 'eps': 1e-12, 'weight_present': True, 'bias_present': True}
#     observed backend operator: aten.native_layer_norm.default
#     task API: torch.nn.functional.layer_norm
#     input:  [1, 64, 640]:float32/strided stride=[40960, 640, 1]; [640]:float32/strided stride=[1]; [640]:float32/strided stride=[1]
#     observed backend output: [1, 64, 640]:float32/strided stride=[40960, 640, 1]; [1, 64, 1]:float32/strided stride=[64, 1, 1]; [1, 64, 1]:float32/strided stride=[64, 1, 1]
#     task output: normalized tensor only; backend mean and rstd are not returned
# V13 source(s): kpgt_base
#     source-resolved parameters: {'normalized_shape': (768,), 'eps': 1e-5, 'weight_present': True, 'bias_present': True}
#     observed backend operator: aten.native_layer_norm.default
#     task API: torch.nn.functional.layer_norm
#     input:  [18, 768]:float32/strided stride=[768, 1]; [768]:float32/strided stride=[1]; [768]:float32/strided stride=[1]
#     observed backend output: [18, 768]:float32/strided stride=[768, 1]; [18, 1]:float32/strided stride=[1, 1]; [18, 1]:float32/strided stride=[1, 1]
#     task output: normalized tensor only; backend mean and rstd are not returned
# V14 source(s): lucaone_gplm
#     source-resolved parameters: {'normalized_shape': (2560,), 'eps': 1e-5, 'weight_present': True, 'bias_present': True}
#     observed backend operator: aten.native_layer_norm.default
#     task API: torch.nn.functional.layer_norm
#     input:  [16, 1, 2560]:float32/strided stride=[2560, 2560, 1]; [2560]:float32/strided stride=[1]; [2560]:float32/strided stride=[1]
#     observed backend output: [16, 1, 2560]:float32/strided stride=[2560, 2560, 1]; [16, 1, 1]:float32/strided stride=[1, 1, 1]; [16, 1, 1]:float32/strided stride=[1, 1, 1]
#     task output: normalized tensor only; backend mean and rstd are not returned
# V15 source(s): marsgt_hgt
#     source-resolved parameters: {'normalized_shape': (64,), 'eps': 1e-5, 'weight_present': True, 'bias_present': True}
#     observed backend operator: aten.native_layer_norm.default
#     task API: torch.nn.functional.layer_norm
#     input:  [16, 64]:float32/strided stride=[64, 1]; [64]:float32/strided stride=[1]; [64]:float32/strided stride=[1]
#     observed backend output: [16, 64]:float32/strided stride=[64, 1]; [16, 1]:float32/strided stride=[1, 1]; [16, 1]:float32/strided stride=[1, 1]
#     task output: normalized tensor only; backend mean and rstd are not returned
# V16 source(s): molformer_pubchem_light
#     source-resolved parameters: {'normalized_shape': (768,), 'eps': 1e-5, 'weight_present': True, 'bias_present': True}
#     observed backend operator: aten.native_layer_norm.default
#     task API: torch.nn.functional.layer_norm
#     input:  [2, 128, 768]:float32/strided stride=[98304, 768, 1]; [768]:float32/strided stride=[1]; [768]:float32/strided stride=[1]
#     observed backend output: [2, 128, 768]:float32/strided stride=[98304, 768, 1]; [2, 128, 1]:float32/strided stride=[128, 1, 1]; [2, 128, 1]:float32/strided stride=[128, 1, 1]
#     task output: normalized tensor only; backend mean and rstd are not returned
# V17 source(s): molgpt_moses_unconditional
#     source-resolved parameters: {'normalized_shape': (256,), 'eps': 1e-5, 'weight_present': True, 'bias_present': True}
#     observed backend operator: aten.native_layer_norm.default
#     task API: torch.nn.functional.layer_norm
#     input:  [4, 54, 256]:float32/strided stride=[13824, 256, 1]; [256]:float32/strided stride=[1]; [256]:float32/strided stride=[1]
#     observed backend output: [4, 54, 256]:float32/strided stride=[13824, 256, 1]; [4, 54, 1]:float32/strided stride=[54, 1, 1]; [4, 54, 1]:float32/strided stride=[54, 1, 1]
#     task output: normalized tensor only; backend mean and rstd are not returned
# V18 source(s): msa_transformer_t12_100m, rna_msm_t10
#     source-resolved parameters: {'normalized_shape': (768,), 'eps': 1e-5, 'weight_present': True, 'bias_present': True}
#     observed backend operator: aten.native_layer_norm.default
#     task API: torch.nn.functional.layer_norm
#     input:  [8, 64, 1, 768]:float32/strided stride=[49152, 768, 768, 1]; [768]:float32/strided stride=[1]; [768]:float32/strided stride=[1]
#     observed backend output: [8, 64, 1, 768]:float32/strided stride=[49152, 768, 768, 1]; [8, 64, 1, 1]:float32/strided stride=[64, 1, 1, 1]; [8, 64, 1, 1]:float32/strided stride=[64, 1, 1, 1]
#     task output: normalized tensor only; backend mean and rstd are not returned
# V19 source(s): nucleotide_transformer_v2_50m
#     source-resolved parameters: {'normalized_shape': (512,), 'eps': 1e-5, 'weight_present': True, 'bias_present': True}
#     observed backend operator: aten.native_layer_norm.default
#     task API: torch.nn.functional.layer_norm
#     input:  [1, 128, 512]:float32/strided stride=[65536, 512, 1]; [512]:float32/strided stride=[1]; [512]:float32/strided stride=[1]
#     observed backend output: [1, 128, 512]:float32/strided stride=[65536, 512, 1]; [1, 128, 1]:float32/strided stride=[128, 1, 1]; [1, 128, 1]:float32/strided stride=[128, 1, 1]
#     task output: normalized tensor only; backend mean and rstd are not returned
# V20 source(s): ontoprotein_protbert_mlm
#     source-resolved parameters: {'normalized_shape': (1024,), 'eps': 1e-12, 'weight_present': True, 'bias_present': True}
#     observed backend operator: aten.native_layer_norm.default
#     task API: torch.nn.functional.layer_norm
#     input:  [1, 64, 1024]:float32/strided stride=[65536, 1024, 1]; [1024]:float32/strided stride=[1]; [1024]:float32/strided stride=[1]
#     observed backend output: [1, 64, 1024]:float32/strided stride=[65536, 1024, 1]; [1, 64, 1]:float32/strided stride=[64, 1, 1]; [1, 64, 1]:float32/strided stride=[64, 1, 1]
#     task output: normalized tensor only; backend mean and rstd are not returned
# V21 source(s): openfold_model_1
#     source-resolved parameters: {'normalized_shape': (128,), 'eps': 1e-5, 'weight_present': True, 'bias_present': True}
#     observed backend operator: aten.native_layer_norm.default
#     task API: torch.nn.functional.layer_norm
#     input:  [16, 16, 128]:float32/strided stride=[2048, 128, 1]; [128]:float32/strided stride=[1]; [128]:float32/strided stride=[1]
#     observed backend output: [16, 16, 128]:float32/strided stride=[2048, 128, 1]; [16, 16, 1]:float32/strided stride=[16, 1, 1]; [16, 16, 1]:float32/strided stride=[16, 1, 1]
#     task output: normalized tensor only; backend mean and rstd are not returned
# V22 source(s): pocket2mol_vn_official
#     source-resolved parameters: {'normalized_shape': (256,), 'eps': 1e-5, 'weight_present': True, 'bias_present': True}
#     observed backend operator: aten.native_layer_norm.default
#     task API: torch.nn.functional.layer_norm
#     input:  [10, 256]:float32/strided stride=[256, 1]; [256]:float32/strided stride=[1]; [256]:float32/strided stride=[1]
#     observed backend output: [10, 256]:float32/strided stride=[256, 1]; [10, 1]:float32/strided stride=[1, 1]; [10, 1]:float32/strided stride=[1, 1]
#     task output: normalized tensor only; backend mean and rstd are not returned
# V23 source(s): progen2_small
#     source-resolved parameters: {'normalized_shape': (1024,), 'eps': 1e-5, 'weight_present': True, 'bias_present': True}
#     observed backend operator: aten.native_layer_norm.default
#     task API: torch.nn.functional.layer_norm
#     input:  [1, 64, 1024]:float32/strided stride=[65536, 1024, 1]; [1024]:float32/strided stride=[1]; [1024]:float32/strided stride=[1]
#     observed backend output: [1, 64, 1024]:float32/strided stride=[65536, 1024, 1]; [1, 64, 1]:float32/strided stride=[64, 1, 1]; [1, 64, 1]:float32/strided stride=[64, 1, 1]
#     task output: normalized tensor only; backend mean and rstd are not returned
# V24 source(s): proteinmpnn_v_48_020
#     source-resolved parameters: {'normalized_shape': (128,), 'eps': 1e-5, 'weight_present': True, 'bias_present': True}
#     observed backend operator: aten.native_layer_norm.default
#     task API: torch.nn.functional.layer_norm
#     input:  [1, 96, 128]:float32/strided stride=[12288, 128, 1]; [128]:float32/strided stride=[1]; [128]:float32/strided stride=[1]
#     observed backend output: [1, 96, 128]:float32/strided stride=[12288, 128, 1]; [1, 96, 1]:float32/strided stride=[96, 1, 1]; [1, 96, 1]:float32/strided stride=[96, 1, 1]
#     task output: normalized tensor only; backend mean and rstd are not returned
# V25 source(s): rhodesign_ss_official
#     source-resolved parameters: {'normalized_shape': (512,), 'eps': 1e-5, 'weight_present': True, 'bias_present': True}
#     observed backend operator: aten.native_layer_norm.default
#     task API: torch.nn.functional.layer_norm
#     input:  [17, 1, 512]:float32/strided stride=[512, 512, 1]; [512]:float32/strided stride=[1]; [512]:float32/strided stride=[1]
#     observed backend output: [17, 1, 512]:float32/strided stride=[512, 512, 1]; [17, 1, 1]:float32/strided stride=[1, 1, 1]; [17, 1, 1]:float32/strided stride=[1, 1, 1]
#     task output: normalized tensor only; backend mean and rstd are not returned
# V26 source(s): rhofold_plus_official
#     source-resolved parameters: {'normalized_shape': (128,), 'eps': 1e-5, 'weight_present': True, 'bias_present': True}
#     observed backend operator: aten.native_layer_norm.default
#     task API: torch.nn.functional.layer_norm
#     input:  [1, 32, 32, 128]:float32/strided stride=[131072, 4096, 128, 1]; [128]:float32/strided stride=[1]; [128]:float32/strided stride=[1]
#     observed backend output: [1, 32, 32, 128]:float32/strided stride=[131072, 4096, 128, 1]; [1, 32, 32, 1]:float32/strided stride=[1024, 32, 1, 1]; [1, 32, 32, 1]:float32/strided stride=[1024, 32, 1, 1]
#     task output: normalized tensor only; backend mean and rstd are not returned
# V27 source(s): rinalmo_micro
#     source-resolved parameters: {'normalized_shape': (480,), 'eps': 1e-5, 'weight_present': True, 'bias_present': True}
#     observed backend operator: aten.native_layer_norm.default
#     task API: torch.nn.functional.layer_norm
#     input:  [1, 128, 480]:float32/strided stride=[61440, 480, 1]; [480]:float32/strided stride=[1]; [480]:float32/strided stride=[1]
#     observed backend output: [1, 128, 480]:float32/strided stride=[61440, 480, 1]; [1, 128, 1]:float32/strided stride=[128, 1, 1]; [1, 128, 1]:float32/strided stride=[128, 1, 1]
#     task output: normalized tensor only; backend mean and rstd are not returned
# V28 source(s): rna_fm_t12
#     source-resolved parameters: {'normalized_shape': (640,), 'eps': 1e-5, 'weight_present': True, 'bias_present': True}
#     observed backend operator: aten.native_layer_norm.default
#     task API: torch.nn.functional.layer_norm
#     input:  [64, 1, 640]:float32/strided stride=[640, 640, 1]; [640]:float32/strided stride=[1]; [640]:float32/strided stride=[1]
#     observed backend output: [64, 1, 640]:float32/strided stride=[640, 640, 1]; [64, 1, 1]:float32/strided stride=[1, 1, 1]; [64, 1, 1]:float32/strided stride=[1, 1, 1]
#     task output: normalized tensor only; backend mean and rstd are not returned
# V29 source(s): scfoundation_mae_autobin
#     source-resolved parameters: {'normalized_shape': (512,), 'eps': 1e-5, 'weight_present': True, 'bias_present': True}
#     observed backend operator: aten.native_layer_norm.default
#     task API: torch.nn.functional.layer_norm
#     input:  [1, 512, 512]:float32/strided stride=[262144, 512, 1]; [512]:float32/strided stride=[1]; [512]:float32/strided stride=[1]
#     observed backend output: [1, 512, 512]:float32/strided stride=[262144, 512, 1]; [1, 512, 1]:float32/strided stride=[512, 1, 1]; [1, 512, 1]:float32/strided stride=[512, 1, 1]
#     task output: normalized tensor only; backend mean and rstd are not returned
# V30 source(s): scgpt_finetune_integration
#     source-resolved parameters: {'normalized_shape': (128,), 'eps': 1e-5, 'weight_present': True, 'bias_present': True}
#     observed backend operator: aten.native_layer_norm.default
#     task API: torch.nn.functional.layer_norm
#     input:  [2, 128]:float32/strided stride=[128, 1]; [128]:float32/strided stride=[1]; [128]:float32/strided stride=[1]
#     observed backend output: [2, 128]:float32/strided stride=[128, 1]; [2, 1]:float32/strided stride=[1, 1]; [2, 1]:float32/strided stride=[1, 1]
#     task output: normalized tensor only; backend mean and rstd are not returned
# V31 source(s): scmvp_multiview_attention
#     source-resolved parameters: {'normalized_shape': (128,), 'eps': 1e-4, 'weight_present': True, 'bias_present': True}
#     observed backend operator: aten.native_layer_norm.default
#     task API: torch.nn.functional.layer_norm
#     input:  [4, 128]:float32/strided stride=[128, 1]; [128]:float32/strided stride=[1]; [128]:float32/strided stride=[1]
#     observed backend output: [4, 128]:float32/strided stride=[128, 1]; [4, 1]:float32/strided stride=[1, 1]; [4, 1]:float32/strided stride=[1, 1]
#     task output: normalized tensor only; backend mean and rstd are not returned
# V32 source(s): splicebert_510nt
#     source-resolved parameters: {'normalized_shape': (512,), 'eps': 1e-12, 'weight_present': True, 'bias_present': True}
#     observed backend operator: aten.native_layer_norm.default
#     task API: torch.nn.functional.layer_norm
#     input:  [2, 128, 512]:float32/strided stride=[65536, 512, 1]; [512]:float32/strided stride=[1]; [512]:float32/strided stride=[1]
#     observed backend output: [2, 128, 512]:float32/strided stride=[65536, 512, 1]; [2, 128, 1]:float32/strided stride=[128, 1, 1]; [2, 128, 1]:float32/strided stride=[128, 1, 1]
#     task output: normalized tensor only; backend mean and rstd are not returned
# V33 source(s): torchmd_net_et_qm9
#     source-resolved parameters: {'normalized_shape': (256,), 'eps': 1e-5, 'weight_present': True, 'bias_present': True}
#     observed backend operator: aten.native_layer_norm.default
#     task API: torch.nn.functional.layer_norm
#     input:  [48, 256]:float32/strided stride=[256, 1]; [256]:float32/strided stride=[1]; [256]:float32/strided stride=[1]
#     observed backend output: [48, 256]:float32/strided stride=[256, 1]; [48, 1]:float32/strided stride=[1, 1]; [48, 1]:float32/strided stride=[1, 1]
#     task output: normalized tensor only; backend mean and rstd are not returned
# V34 source(s): uce_4layer
#     source-resolved parameters: {'normalized_shape': (1280,), 'eps': 1e-5, 'weight_present': True, 'bias_present': True}
#     observed backend operator: aten.native_layer_norm.default
#     task API: torch.nn.functional.layer_norm
#     input:  [128, 2, 1280]:float32/strided stride=[2560, 1280, 1]; [1280]:float32/strided stride=[1]; [1280]:float32/strided stride=[1]
#     observed backend output: [128, 2, 1280]:float32/strided stride=[2560, 1280, 1]; [128, 2, 1]:float32/strided stride=[2, 1, 1]; [128, 2, 1]:float32/strided stride=[2, 1, 1]
#     task output: normalized tensor only; backend mean and rstd are not returned
# V35 source(s): unimol_molecule_base
#     source-resolved parameters: {'normalized_shape': (512,), 'eps': 1e-5, 'weight_present': True, 'bias_present': True}
#     observed backend operator: aten.native_layer_norm.default
#     task API: torch.nn.functional.layer_norm
#     input:  [2, 64, 512]:float32/strided stride=[32768, 512, 1]; [512]:float32/strided stride=[1]; [512]:float32/strided stride=[1]
#     observed backend output: [2, 64, 512]:float32/strided stride=[32768, 512, 1]; [2, 64, 1]:float32/strided stride=[64, 1, 1]; [2, 64, 1]:float32/strided stride=[64, 1, 1]
#     task output: normalized tensor only; backend mean and rstd are not returned

import torch


class Model(torch.nn.Module):
    def forward(self, input, normalized_shape, weight, bias, eps):
        return torch.nn.functional.layer_norm(
            input, normalized_shape, weight, bias, eps
        )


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
        _make_tensor([1, 32, 32, 128], 'float32', [131072, 4096, 128, 1]),
        [128],
        _make_tensor([128], 'float32', [1]),
        _make_tensor([128], 'float32', [1]),
        1e-05,
    ]
