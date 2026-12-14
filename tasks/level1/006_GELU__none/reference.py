# VitaKernels operator: 006_GELU__none
# Representative model signatures; see THIRD_PARTY.md for source projects.
# V01 source(s): alphagenome_pytorch_community
#     observed backend operator: aten.gelu.default
#     task API: torch.nn.functional.gelu
#     source-resolved parameters: {'approximate': 'none'}
#     resolved case: exact GELU (former U -> A, ignoring stride).
#     input:  [1, 4, 4, 128]:float32/strided stride=[2048, 512, 128, 1]
#     observed backend output: [1, 4, 4, 128]:float32/strided stride=[2048, 512, 128, 1]
# V02 source(s): borzoi_micro
#     source-resolved parameters: {'approximate': 'tanh'}
#     observed backend operator: aten.gelu.default
#     task API: torch.nn.functional.gelu
#     input:  [1, 1536, 8192]:float32/strided stride=[12582912, 8192, 1]
#     observed backend output: [1, 1536, 8192]:float32/strided stride=[12582912, 8192, 1]
# V03 source(s): dnabert2_117m
#     source-resolved parameters: {'approximate': 'none'}
#     observed backend operator: aten.gelu.default
#     task API: torch.nn.functional.gelu
#     input:  [1, 128, 3072]:float32/strided stride=[786432, 6144, 1]
#     observed backend output: [1, 128, 3072]:float32/strided stride=[393216, 3072, 1]
# V04 source(s): esm3_sm_open_v1
#     source-resolved parameters: {'approximate': 'none'}
#     observed backend operator: aten.gelu.default
#     task API: torch.nn.functional.gelu
#     input:  [1, 16, 1536]:float32/strided stride=[24576, 1536, 1]
#     observed backend output: [1, 16, 1536]:float32/strided stride=[24576, 1536, 1]
# V05 source(s): evo1_8k_base_official
#     observed backend operator: aten.gelu.default
#     task API: torch.nn.functional.gelu
#     source-resolved parameters: {'approximate': 'none'}
#     resolved case: exact GELU (former U -> A, ignoring stride).
#     input:  [1, 256, 10928]:bfloat16/strided stride=[2797568, 10928, 1]
#     observed backend output: [1, 256, 10928]:bfloat16/strided stride=[2797568, 10928, 1]
# V06 source(s): generna_medium_pretraining
#     source-resolved parameters: {'approximate': 'none'}
#     observed backend operator: aten.gelu.default
#     task API: torch.nn.functional.gelu
#     input:  [1, 128, 4096]:float32/strided stride=[524288, 4096, 1]
#     observed backend output: [1, 128, 4096]:float32/strided stride=[524288, 4096, 1]
# V07 source(s): gp_molformer_uniq, molformer_pubchem_light
#     source-resolved parameters: {'approximate': 'none'}
#     observed backend operator: aten.gelu.default
#     task API: torch.nn.functional.gelu
#     input:  [2, 128, 768]:float32/strided stride=[98304, 768, 1]
#     observed backend output: [2, 128, 768]:float32/strided stride=[98304, 768, 1]
# V08 source(s): hyenadna_tiny_1k_d256
#     source-resolved parameters: {'approximate': 'tanh'}
#     observed backend operator: aten.gelu.default
#     task API: torch.nn.functional.gelu
#     input:  [2, 256, 1024]:float32/strided stride=[262144, 1024, 1]
#     observed backend output: [2, 256, 1024]:float32/strided stride=[262144, 1024, 1]
# V09 source(s): kpgt_base
#     source-resolved parameters: {'approximate': 'none'}
#     observed backend operator: aten.gelu.default
#     task API: torch.nn.functional.gelu
#     input:  [18, 3072]:float32/strided stride=[3072, 1]
#     observed backend output: [18, 3072]:float32/strided stride=[3072, 1]
# V10 source(s): lucaone_gplm
#     source-resolved parameters: {'approximate': 'none'}
#     observed backend operator: aten.gelu.default
#     task API: torch.nn.functional.gelu
#     input:  [1, 2048]:float32/strided stride=[2048, 1]
#     observed backend output: [1, 2048]:float32/strided stride=[2048, 1]
# V11 source(s): marsgt_hgt
#     source-resolved parameters: {'approximate': 'none'}
#     observed backend operator: aten.gelu.default
#     task API: torch.nn.functional.gelu
#     input:  [36, 64]:float32/strided stride=[64, 1]
#     observed backend output: [36, 64]:float32/strided stride=[64, 1]
# V12 source(s): molgpt_moses_unconditional
#     source-resolved parameters: {'approximate': 'none'}
#     observed backend operator: aten.gelu.default
#     task API: torch.nn.functional.gelu
#     input:  [4, 54, 1024]:float32/strided stride=[55296, 1024, 1]
#     observed backend output: [4, 54, 1024]:float32/strided stride=[55296, 1024, 1]
# V13 source(s): nucleotide_transformer_v2_50m
#     source-resolved parameters: {'approximate': 'none'}
#     observed backend operator: aten.gelu.default
#     task API: torch.nn.functional.gelu
#     input:  [1, 128, 512]:float32/strided stride=[65536, 512, 1]
#     observed backend output: [1, 128, 512]:float32/strided stride=[65536, 512, 1]
# V14 source(s): ontoprotein_protbert_mlm
#     source-resolved parameters: {'approximate': 'none'}
#     observed backend operator: aten.gelu.default
#     task API: torch.nn.functional.gelu
#     input:  [1, 64, 4096]:float32/strided stride=[262144, 4096, 1]
#     observed backend output: [1, 64, 4096]:float32/strided stride=[262144, 4096, 1]
# V15 source(s): proteinmpnn_v_48_020
#     source-resolved parameters: {'approximate': 'none'}
#     observed backend operator: aten.gelu.default
#     task API: torch.nn.functional.gelu
#     input:  [1, 96, 48, 128]:float32/strided stride=[589824, 6144, 128, 1]
#     observed backend output: [1, 96, 48, 128]:float32/strided stride=[589824, 6144, 128, 1]
# V16 source(s): rinalmo_micro
#     source-resolved parameters: {'approximate': 'none'}
#     observed backend operator: aten.gelu.default
#     task API: torch.nn.functional.gelu
#     input:  [1, 128, 480]:float32/strided stride=[61440, 480, 1]
#     observed backend output: [1, 128, 480]:float32/strided stride=[61440, 480, 1]
# V17 source(s): scfoundation_mae_autobin
#     observed backend operator: aten.gelu.default
#     task API: torch.nn.functional.gelu
#     source-resolved parameters: {'approximate': 'none'}
#     resolved case: exact GELU (former U -> A, ignoring stride).
#     input:  [1, 512, 2048]:float32/strided stride=[1048576, 2048, 1]
#     observed backend output: [1, 512, 2048]:float32/strided stride=[1048576, 2048, 1]
# V18 source(s): splicebert_510nt
#     source-resolved parameters: {'approximate': 'none'}
#     observed backend operator: aten.gelu.default
#     task API: torch.nn.functional.gelu
#     input:  [2, 128, 2048]:float32/strided stride=[262144, 2048, 1]
#     observed backend output: [2, 128, 2048]:float32/strided stride=[262144, 2048, 1]
# V19 source(s): uce_4layer
#     source-resolved parameters: {'approximate': 'none'}
#     observed backend operator: aten.gelu.default
#     task API: torch.nn.functional.gelu
#     input:  [128, 2, 1280]:float32/strided stride=[2560, 1280, 1]
#     observed backend output: [128, 2, 1280]:float32/strided stride=[2560, 1280, 1]
# V20 source(s): unimol_molecule_base
#     observed backend operator: aten.gelu.default
#     task API: torch.nn.functional.gelu
#     source-resolved parameters: {'approximate': 'none'}
#     resolved case: exact GELU (former U -> A, ignoring stride).
#     input:  [2, 64, 2048]:float32/strided stride=[131072, 2048, 1]
#     observed backend output: [2, 64, 2048]:float32/strided stride=[131072, 2048, 1]

import torch


class Model(torch.nn.Module):
    def forward(self, *args):
        return torch.nn.functional.gelu(*args, approximate='none')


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
        _make_tensor([1, 1536, 8192], 'float32', [12582912, 8192, 1]),
    ]
