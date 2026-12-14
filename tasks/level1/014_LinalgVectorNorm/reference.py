# VitaKernels operator: 014_LinalgVectorNorm
# Representative model signatures; see THIRD_PARTY.md for source projects.
# V01 source(s): boltz1_full_official
#     source-resolved parameters: {'ord': 2, 'dim': -1, 'keepdim': True}
#     observed backend operator: aten.linalg_vector_norm.default
#     task API: torch.linalg.vector_norm
#     input:  [8, 3]:float32/strided stride=[3, 1]
#     observed backend output: [8, 1]:float32/strided stride=[1, 1]
# V02 source(s): diffdock_v1_1_score_official
#     source-resolved parameters: {'ord': 2, 'dim': -1, 'keepdim': True}
#     observed backend operator: aten.linalg_vector_norm.default
#     task API: torch.linalg.vector_norm
#     input:  [48, 3]:float32/strided stride=[3, 1]
#     observed backend output: [48, 1]:float32/strided stride=[1, 1]
# V03 source(s): esm3_sm_open_v1
#     source-resolved parameters: {'ord': 2, 'dim': -1, 'keepdim': False}
#     observed backend operator: aten.linalg_vector_norm.default
#     task API: torch.linalg.vector_norm
#     input:  [1, 256, 16, 16, 3]:float32/strided stride=[196608, 1, 12288, 768, 256]
#     observed backend output: [1, 256, 16, 16]:float32/strided stride=[65536, 256, 16, 1]
# V04 source(s): evo1_8k_base_official
#     source-resolved parameters: {'ord': 2, 'dim': -1, 'keepdim': True}
#     observed backend operator: aten.linalg_vector_norm.default
#     task API: torch.linalg.vector_norm
#     input:  [1, 256, 4096]:bfloat16/strided stride=[1048576, 4096, 1]
#     observed backend output: [1, 256, 1]:bfloat16/strided stride=[256, 1, 1]
# V05 source(s): mace_multireference_official
#     source-resolved parameters: {'ord': 2, 'dim': -1, 'keepdim': True}
#     observed backend operator: aten.linalg_vector_norm.default
#     task API: torch.linalg.vector_norm
#     input:  [12, 3]:float64/strided stride=[3, 1]
#     observed backend output: [12, 1]:float64/strided stride=[1, 1]
# V06 source(s): openfold_model_1
#     source-resolved parameters: {'ord': 2, 'dim': -1, 'keepdim': True}
#     observed backend operator: aten.linalg_vector_norm.default
#     task API: torch.linalg.vector_norm
#     input:  [16, 4]:float32/strided stride=[4, 1]
#     observed backend output: [16, 1]:float32/strided stride=[1, 1]
# V07 source(s): pocket2mol_vn_official
#     source-resolved parameters: {'ord': 2, 'dim': -1, 'keepdim': False}
#     observed backend operator: aten.linalg_vector_norm.default
#     task API: torch.linalg.vector_norm
#     input:  [10, 64, 3]:float32/strided stride=[192, 1, 64]
#     observed backend output: [10, 64]:float32/strided stride=[64, 1]
# V08 source(s): rhodesign_ss_official
#     source-resolved parameters: {'ord': 2, 'dim': 2, 'keepdim': True}
#     observed backend operator: aten.linalg_vector_norm.default
#     task API: torch.linalg.vector_norm
#     input:  [1, 16, 3]:float32/strided stride=[48, 3, 1]
#     observed backend output: [1, 16, 1]:float32/strided stride=[16, 1, 1]
# V09 source(s): rhofold_plus_official
#     source-resolved parameters: {'ord': 2, 'dim': -1, 'keepdim': True}
#     observed backend operator: aten.linalg_vector_norm.default
#     task API: torch.linalg.vector_norm
#     input:  [1, 32, 4]:float32/strided stride=[128, 4, 1]
#     observed backend output: [1, 32, 1]:float32/strided stride=[32, 1, 1]
# V10 source(s): scgpt_finetune_integration
#     source-resolved parameters: {'ord': 2, 'dim': 1, 'keepdim': True}
#     observed backend operator: aten.linalg_vector_norm.default
#     task API: torch.linalg.vector_norm
#     input:  [2, 128]:float32/strided stride=[16384, 1]
#     observed backend output: [2, 1]:float32/strided stride=[1, 1]
# V11 source(s): torchmd_net_et_qm9
#     source-resolved parameters: {'ord': 2, 'dim': 1, 'keepdim': True}
#     observed backend operator: aten.linalg_vector_norm.default
#     task API: torch.linalg.vector_norm
#     input:  [384, 3]:float32/strided stride=[3, 1]
#     observed backend output: [384, 1]:float32/strided stride=[1, 1]
# V12 source(s): uce_4layer
#     source-resolved parameters: {'ord': 2, 'dim': 1, 'keepdim': True}
#     observed backend operator: aten.linalg_vector_norm.default
#     task API: torch.linalg.vector_norm
#     input:  [2, 1280]:float32/strided stride=[1280, 1]
#     observed backend output: [2, 1]:float32/strided stride=[1, 1]

import torch


class Model(torch.nn.Module):
    def forward(self, *args):
        return torch.linalg.vector_norm(*args)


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
        _make_tensor([1, 32, 4], 'float32', [128, 4, 1]),
        2.0,
        [-1],
        True,
    ]
