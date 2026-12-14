# VitaKernels operator: 009_BatchNorm
# Representative model signatures; see THIRD_PARTY.md for source projects.
# V01 source(s): borzoi_micro
#     source-resolved parameters: {'training': False, 'momentum': 0.1, 'eps': 1e-3, 'affine': True, 'track_running_stats': True}
#     observed backend operator: aten.cudnn_batch_norm.default
#     task API: torch.nn.functional.batch_norm
#     input:  [1, 1536, 8192]:float32/strided stride=[12582912, 8192, 1]; [1536]:float32/strided stride=[1]; [1536]:float32/strided stride=[1]; [1536]:float32/strided stride=[1]; [1536]:float32/strided stride=[1]
#     observed backend output: [1, 1536, 8192]:float32/strided stride=[12582912, 8192, 1]; [0]:float32/strided stride=[1]; [0]:float32/strided stride=[1]; [0]:uint8/strided stride=[1]
#     task output: normalized tensor only; backend reserve/statistics are not returned
# V02 source(s): drugban_vanilla
#     source-resolved parameters: {'training': False, 'momentum': 0.1, 'eps': 1e-5, 'affine': True, 'track_running_stats': True}
#     observed backend operator: aten.cudnn_batch_norm.default
#     task API: torch.nn.functional.batch_norm
#     input:  [2, 128, 1198]:float32/strided stride=[153344, 1198, 1]; [128]:float32/strided stride=[1]; [128]:float32/strided stride=[1]; [128]:float32/strided stride=[1]; [128]:float32/strided stride=[1]
#     observed backend output: [2, 128, 1198]:float32/strided stride=[153344, 1198, 1]; [0]:float32/strided stride=[1]; [0]:float32/strided stride=[1]; [0]:uint8/strided stride=[1]
#     task output: normalized tensor only; backend reserve/statistics are not returned
# V03 source(s): drugban_vanilla
#     source-resolved parameters: {'training': False, 'momentum': 0.1, 'eps': 1e-5, 'affine': True, 'track_running_stats': True}
#     observed backend operator: aten.native_batch_norm.default
#     task API: torch.nn.functional.batch_norm
#     input:  [580, 128]:float32/strided stride=[128, 1]; [128]:float32/strided stride=[1]; [128]:float32/strided stride=[1]; [128]:float32/strided stride=[1]; [128]:float32/strided stride=[1]
#     observed backend output: [580, 128]:float32/strided stride=[128, 1]; [128]:float32/strided stride=[1]; [128]:float32/strided stride=[1]
#     task output: normalized tensor only; backend statistics are not returned
# V04 source(s): enformer_official, isoformer_official
#     source-resolved parameters: {'training': False, 'momentum': 0.1, 'eps': 1e-5, 'affine': True, 'track_running_stats': True}
#     observed backend operator: aten.cudnn_batch_norm.default
#     task API: torch.nn.functional.batch_norm
#     input:  [1, 768, 98304]:float32/strided stride=[75497472, 98304, 1]; [768]:float32/strided stride=[1]; [768]:float32/strided stride=[1]; [768]:float32/strided stride=[1]; [768]:float32/strided stride=[1]
#     observed backend output: [1, 768, 98304]:float32/strided stride=[75497472, 98304, 1]; [0]:float32/strided stride=[1]; [0]:float32/strided stride=[1]; [0]:uint8/strided stride=[1]
#     task output: normalized tensor only; backend reserve/statistics are not returned
# V05 source(s): glue_scglue_default
#     source-resolved parameters: {'training': False, 'momentum': 0.1, 'eps': 1e-5, 'affine': True, 'track_running_stats': True}
#     observed backend operator: aten.native_batch_norm.default
#     task API: torch.nn.functional.batch_norm
#     input:  [4, 256]:float32/strided stride=[256, 1]; [256]:float32/strided stride=[1]; [256]:float32/strided stride=[1]; [256]:float32/strided stride=[1]; [256]:float32/strided stride=[1]
#     observed backend output: [4, 256]:float32/strided stride=[256, 1]; [256]:float32/strided stride=[1]; [256]:float32/strided stride=[1]
#     task output: normalized tensor only; backend statistics are not returned
# V06 source(s): molebert_gin_graphpred
#     source-resolved parameters: {'training': False, 'momentum': 0.1, 'eps': 1e-5, 'affine': True, 'track_running_stats': True}
#     observed backend operator: aten.native_batch_norm.default
#     task API: torch.nn.functional.batch_norm
#     input:  [64, 300]:float32/strided stride=[300, 1]; [300]:float32/strided stride=[1]; [300]:float32/strided stride=[1]; [300]:float32/strided stride=[1]; [300]:float32/strided stride=[1]
#     observed backend output: [64, 300]:float32/strided stride=[300, 1]; [300]:float32/strided stride=[1]; [300]:float32/strided stride=[1]
#     task output: normalized tensor only; backend statistics are not returned
# V07 source(s): rfamgen_rf00234_cmvae
#     source-resolved parameters: {'training': False, 'momentum': 0.1, 'eps': 1e-5, 'affine': True, 'track_running_stats': True}
#     observed backend operator: aten.cudnn_batch_norm.default
#     task API: torch.nn.functional.batch_norm
#     input:  [2, 5, 347]:float32/strided stride=[1735, 347, 1]; [5]:float32/strided stride=[1]; [5]:float32/strided stride=[1]; [5]:float32/strided stride=[1]; [5]:float32/strided stride=[1]
#     observed backend output: [2, 5, 347]:float32/strided stride=[1735, 347, 1]; [0]:float32/strided stride=[1]; [0]:float32/strided stride=[1]; [0]:uint8/strided stride=[1]
#     task output: normalized tensor only; backend reserve/statistics are not returned
# V08 source(s): rfamgen_rf00234_cmvae
#     source-resolved parameters: {'training': False, 'momentum': 0.1, 'eps': 1e-5, 'affine': True, 'track_running_stats': True}
#     observed backend operator: aten.native_batch_norm.default
#     task API: torch.nn.functional.batch_norm
#     input:  [2, 128]:float32/strided stride=[128, 1]; [128]:float32/strided stride=[1]; [128]:float32/strided stride=[1]; [128]:float32/strided stride=[1]; [128]:float32/strided stride=[1]
#     observed backend output: [2, 128]:float32/strided stride=[128, 1]; [128]:float32/strided stride=[1]; [128]:float32/strided stride=[1]
#     task output: normalized tensor only; backend statistics are not returned
# V09 source(s): scbutterfly_b_rna_atac
#     source-resolved parameters: {'training': False, 'momentum': 0.1, 'eps': 1e-5, 'affine': True, 'track_running_stats': True}
#     observed backend operator: aten.native_batch_norm.default
#     task API: torch.nn.functional.batch_norm
#     input:  [4, 128]:float32/strided stride=[128, 1]; [128]:float32/strided stride=[1]; [128]:float32/strided stride=[1]; [128]:float32/strided stride=[1]; [128]:float32/strided stride=[1]
#     observed backend output: [4, 128]:float32/strided stride=[128, 1]; [128]:float32/strided stride=[1]; [128]:float32/strided stride=[1]
#     task output: normalized tensor only; backend statistics are not returned
# V10 source(s): scgpt_finetune_integration
#     source-resolved parameters: {'training': False, 'momentum': 0.1, 'eps': 6.1e-5, 'affine': False, 'track_running_stats': True}
#     observed backend operator: aten.native_batch_norm.default
#     task API: torch.nn.functional.batch_norm
#     input:  [2, 128, 128]:float32/strided stride=[16384, 1, 128]; [128]:float32/strided stride=[1]; [128]:float32/strided stride=[1]
#     observed backend output: [2, 128, 128]:float32/strided stride=[16384, 1, 128]; [128]:float32/strided stride=[1]; [128]:float32/strided stride=[1]
#     task output: normalized tensor only; backend statistics are not returned
# V11 source(s): scmvp_multiview_attention
#     source-resolved parameters: {'training': False, 'momentum': 0.01, 'eps': 1e-4, 'affine': True, 'track_running_stats': True}
#     observed backend operator: aten.native_batch_norm.default
#     task API: torch.nn.functional.batch_norm
#     input:  [4, 128]:float32/strided stride=[128, 1]; [128]:float32/strided stride=[1]; [128]:float32/strided stride=[1]; [128]:float32/strided stride=[1]; [128]:float32/strided stride=[1]
#     observed backend output: [4, 128]:float32/strided stride=[128, 1]; [128]:float32/strided stride=[1]; [128]:float32/strided stride=[1]
#     task output: normalized tensor only; backend statistics are not returned

import torch


class Model(torch.nn.Module):
    def forward(self, input, weight, bias, running_mean, running_var, training, momentum, eps):
        return torch.nn.functional.batch_norm(
            input, running_mean, running_var, weight, bias, training, momentum, eps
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
        _make_tensor([1, 768, 98304], 'float32', [75497472, 98304, 1]),
        _make_tensor([768], 'float32', [1]),
        _make_tensor([768], 'float32', [1]),
        _make_tensor([768], 'float32', [1]),
        _make_positive_tensor([768], 'float32', [1]),
        False,
        0.1,
        1e-05,
    ]
