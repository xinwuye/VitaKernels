# VitaKernels operator: 012_Pow
# Representative model signatures; see THIRD_PARTY.md for source projects.
# V01 source(s): alphafold3_pytorch_reference, boltz1_full_official
#     source-resolved parameters: {'boltz_exponent': 2, 'alphafold3_source_exponents': (2, -0.5)}
#     observed backend operator: aten.pow.Tensor_Scalar
#     task API: torch.pow
#     input:  [1, 1, 1]:float32/strided stride=[1, 1, 1]
#     observed backend output: [1, 1, 1]:float32/strided stride=[1, 1, 1]
# V02 source(s): alphagenome_pytorch_community
#     source-resolved parameters: {'exponent': 2}
#     observed backend operator: aten.pow.Tensor_Scalar
#     task API: torch.pow
#     input:  [1, 4, 4, 128]:float32/strided stride=[2048, 512, 128, 1]
#     observed backend output: [1, 4, 4, 128]:float32/strided stride=[2048, 512, 128, 1]
# V03 source(s): biot5_plus_base
#     source-resolved parameters: {'exponent': 2}
#     observed backend operator: aten.pow.Tensor_Scalar
#     task API: torch.pow
#     input:  [1, 32, 768]:float32/strided stride=[24576, 768, 1]
#     observed backend output: [1, 32, 768]:float32/strided stride=[24576, 768, 1]
# V04 source(s): caduceus_lm_d128_n2
#     source-resolved parameters: {'exponent': 2}
#     observed backend operator: aten.pow.Tensor_Scalar
#     task API: torch.pow
#     input:  [2, 256, 128]:float32/strided stride=[32768, 128, 1]
#     observed backend output: [2, 256, 128]:float32/strided stride=[32768, 128, 1]
# V05 source(s): diffdock_v1_1_score_official
#     source-resolved parameters: {'exponent': -0.5}
#     observed backend operator: aten.pow.Tensor_Scalar
#     task API: torch.pow
#     input:  [10]:float32/strided stride=[1]
#     observed backend output: [10]:float32/strided stride=[1]
# V06 source(s): enformer_official, isoformer_official
#     source-resolved parameters: {'base_tensor_value': 2.0, 'exponent_role': 'tensor'}
#     observed backend operator: aten.pow.Tensor_Tensor
#     task API: torch.pow
#     input:  []:float32/strided stride=[]; [32]:float32/strided stride=[1]
#     observed backend output: [32]:float32/strided stride=[1]
# V07 source(s): esm3_sm_open_v1
#     source-resolved parameters: {'exponent': 2}
#     observed backend operator: aten.pow.Tensor_Scalar
#     task API: torch.pow
#     input:  [1, 16, 16]:float32/strided stride=[256, 16, 1]
#     observed backend output: [1, 16, 16]:float32/strided stride=[256, 16, 1]
# V08 source(s): mace_multireference_official
#     source-resolved parameters: {'exponent_tensor_values': (6, 7, 8), 'exponent_dtype': 'int32'}
#     observed backend operator: aten.pow.Tensor_Tensor
#     task API: torch.pow
#     input:  [12, 1]:float64/strided stride=[1, 1]; []:int32/strided stride=[]
#     observed backend output: [12, 1]:float64/strided stride=[1, 1]
# V09 source(s): molt5_small
#     source-resolved parameters: {'exponent': 2}
#     observed backend operator: aten.pow.Tensor_Scalar
#     task API: torch.pow
#     input:  [1, 64, 512]:float32/strided stride=[32768, 512, 1]
#     observed backend output: [1, 64, 512]:float32/strided stride=[32768, 512, 1]
# V10 source(s): openfold_model_1
#     source-resolved parameters: {'exponent': 2}
#     observed backend operator: aten.pow.Tensor_Scalar
#     task API: torch.pow
#     input:  [16]:float32/strided stride=[3]
#     observed backend output: [16]:float32/strided stride=[1]
# V11 source(s): pocket2mol_vn_official
#     source-resolved parameters: {'exponent': 2}
#     observed backend operator: aten.pow.Tensor_Scalar
#     task API: torch.pow
#     input:  [90, 60]:float32/strided stride=[60, 1]
#     observed backend output: [90, 60]:float32/strided stride=[60, 1]
# V12 source(s): progen2_small
#     source-resolved parameters: {'exponent': 3}
#     observed backend operator: aten.pow.Tensor_Scalar
#     task API: torch.pow
#     input:  [1, 64, 4096]:float32/strided stride=[262144, 4096, 1]
#     observed backend output: [1, 64, 4096]:float32/strided stride=[262144, 4096, 1]
# V13 source(s): proteinmpnn_v_48_020
#     source-resolved parameters: {'exponent': 2}
#     observed backend operator: aten.pow.Tensor_Scalar
#     task API: torch.pow
#     input:  [1, 96, 48, 16]:float32/strided stride=[73728, 768, 16, 1]
#     observed backend output: [1, 96, 48, 16]:float32/strided stride=[73728, 768, 16, 1]
# V14 source(s): rhodesign_ss_official
#     source-resolved parameters: {'exponent': 2}
#     observed backend operator: aten.pow.Tensor_Scalar
#     task API: torch.pow
#     input:  [1, 16, 3]:float32/strided stride=[48, 3, 1]
#     observed backend output: [1, 16, 3]:float32/strided stride=[48, 3, 1]
# V15 source(s): rhofold_plus_official
#     source-resolved parameters: {'exponent': 2}
#     observed backend operator: aten.pow.Tensor_Scalar
#     task API: torch.pow
#     input:  [1, 32, 32, 12, 4, 3]:float32/strided stride=[147456, 4608, 144, 12, 3, 1]
#     observed backend output: [1, 32, 32, 12, 4, 3]:float32/strided stride=[147456, 4608, 144, 12, 3, 1]
# V16 source(s): scfoundation_mae_autobin
#     source-resolved parameters: {'exponent': 2}
#     observed backend operator: aten.pow.Tensor_Scalar
#     task API: torch.pow
#     input:  [1, 8, 512, 64]:float32/strided stride=[262144, 64, 512, 1]
#     observed backend output: [1, 8, 512, 64]:float32/strided stride=[262144, 64, 512, 1]
# V17 source(s): scgpt_finetune_integration
#     source-resolved parameters: {'exponent': 2}
#     observed backend operator: aten.pow.Tensor_Scalar
#     task API: torch.pow
#     input:  [2, 2]:float32/strided stride=[2, 1]
#     observed backend output: [2, 2]:float32/strided stride=[2, 1]
# V18 source(s): scmvp_multiview_attention
#     source-resolved parameters: {'exponent': 2}
#     observed backend operator: aten.pow.Tensor_Scalar
#     task API: torch.pow
#     input:  [4, 20, 5]:float32/strided stride=[100, 5, 1]
#     observed backend output: [4, 20, 5]:float32/strided stride=[100, 5, 1]
# V19 source(s): scprotein_stage2_gcn
#     source-resolved parameters: {'exponent': -0.5}
#     observed backend operator: aten.pow.Tensor_Scalar
#     task API: torch.pow
#     input:  [256]:float32/strided stride=[1]
#     observed backend output: [256]:float32/strided stride=[1]
# V20 source(s): torchmd_net_et_qm9
#     source-resolved parameters: {'exponent': 2}
#     observed backend operator: aten.pow.Tensor_Scalar
#     task API: torch.pow
#     input:  [384, 64]:float32/strided stride=[64, 1]
#     observed backend output: [384, 64]:float32/strided stride=[64, 1]
# V21 source(s): unimol_molecule_base
#     source-resolved parameters: {'exponent': 2}
#     observed backend operator: aten.pow.Tensor_Scalar
#     task API: torch.pow
#     input:  [2, 64, 64, 128]:float32/strided stride=[524288, 8192, 128, 1]
#     observed backend output: [2, 64, 64, 128]:float32/strided stride=[524288, 8192, 128, 1]

import torch


class Model(torch.nn.Module):
    def forward(self, *args):
        return torch.pow(*args)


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
        _make_positive_tensor([1, 32, 32, 12, 4, 3], 'float32', [147456, 4608, 144, 12, 3, 1]),
        2,
    ]
