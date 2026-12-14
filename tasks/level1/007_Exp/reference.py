# VitaKernels operator: 007_Exp
# Representative model signatures; see THIRD_PARTY.md for source projects.
# V01 source(s): alphagenome_pytorch_community
#     observed backend operator: aten.exp.default
#     task API: torch.exp
#     input:  [64]:float32/strided stride=[1]
#     observed backend output: [64]:float32/strided stride=[1]
# V02 source(s): caduceus_lm_d128_n2
#     observed backend operator: aten.exp.default
#     task API: torch.exp
#     input:  [2, 256, 16]:float32/strided stride=[4096, 16, 1]
#     observed backend output: [2, 256, 16]:float32/strided stride=[4096, 16, 1]
# V03 source(s): diffdock_v1_1_score_official
#     observed backend operator: aten.exp.default
#     task API: torch.exp
#     input:  [32]:float32/strided stride=[1]
#     observed backend output: [32]:float32/strided stride=[1]
# V04 source(s): enformer_official, isoformer_official
#     observed backend operator: aten.exp.default
#     task API: torch.exp
#     input:  [1, 3071, 32]:float32/strided stride=[98272, 32, 1]
#     observed backend output: [1, 3071, 32]:float32/strided stride=[98272, 32, 1]
# V05 source(s): esm3_sm_open_v1, rhodesign_ss_official
#     observed backend operator: aten.exp.default
#     task API: torch.exp
#     input:  [1, 16, 16]:float32/strided stride=[256, 16, 1]
#     observed backend output: [1, 16, 16]:float32/strided stride=[256, 16, 1]
# V06 source(s): evo1_8k_base_official
#     observed backend operator: aten.exp.default
#     task API: torch.exp
#     input:  [4096, 8, 256]:complex64/strided stride=[2048, 256, 1]
#     observed backend output: [4096, 8, 256]:complex64/strided stride=[2048, 256, 1]
# V07 source(s): glue_scglue_default
#     observed backend operator: aten.exp.default
#     task API: torch.exp
#     input:  [4, 32]:float32/strided stride=[32, 1]
#     observed backend output: [4, 32]:float32/strided stride=[32, 1]
# V08 source(s): hyenadna_tiny_1k_d256
#     observed backend operator: aten.exp.default
#     task API: torch.exp
#     input:  [1, 256, 256]:float32/strided stride=[65536, 256, 1]
#     observed backend output: [1, 256, 256]:float32/strided stride=[65536, 256, 1]
# V09 source(s): mace_multireference_official
#     observed backend operator: aten.exp.default
#     task API: torch.exp
#     input:  [12, 1]:float64/strided stride=[1, 1]
#     observed backend output: [12, 1]:float64/strided stride=[1, 1]
# V10 source(s): pocket2mol_vn_official
#     observed backend operator: aten.exp.default
#     task API: torch.exp
#     input:  [90, 60]:float32/strided stride=[60, 1]
#     observed backend output: [90, 60]:float32/strided stride=[60, 1]
# V11 source(s): proteinmpnn_v_48_020
#     observed backend operator: aten.exp.default
#     task API: torch.exp
#     input:  [1, 96, 48, 16]:float32/strided stride=[73728, 768, 16, 1]
#     observed backend output: [1, 96, 48, 16]:float32/strided stride=[73728, 768, 16, 1]
# V12 source(s): scfoundation_mae_autobin
#     observed backend operator: aten.exp.default
#     task API: torch.exp
#     input:  [1, 8, 512, 266]:float32/strided stride=[1089536, 136192, 266, 1]
#     observed backend output: [1, 8, 512, 266]:float32/strided stride=[1089536, 136192, 266, 1]
# V13 source(s): scmvp_multiview_attention
#     observed backend operator: aten.exp.default
#     task API: torch.exp
#     input:  [4, 20]:float32/strided stride=[20, 1]
#     observed backend output: [4, 20]:float32/strided stride=[20, 1]
# V14 source(s): torchmd_net_et_qm9
#     observed backend operator: aten.exp.default
#     task API: torch.exp
#     input:  [384, 64]:float32/strided stride=[64, 1]
#     observed backend output: [384, 64]:float32/strided stride=[64, 1]
# V15 source(s): unimol_molecule_base
#     observed backend operator: aten.exp.default
#     task API: torch.exp
#     input:  [2, 64, 64, 128]:float32/strided stride=[524288, 8192, 128, 1]
#     observed backend output: [2, 64, 64, 128]:float32/strided stride=[524288, 8192, 128, 1]

import torch


class Model(torch.nn.Module):
    def forward(self, *args):
        return torch.exp(*args)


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
        _make_tensor([4096, 8, 256], 'complex64', [2048, 256, 1]),
    ]
