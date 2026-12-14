"""Rule-driven Level-1 cases with fixed, seed-derived random tensor values."""

from __future__ import annotations

import random
from typing import Any

import torch

from vitakernels.inputs.generation import cpu_generator
from vitakernels.inputs.level1_ranks import rank_options
from vitakernels.evaluation.schema import CasePurpose, CaseSpec, EvaluationSetName, PlannedCaseData, TaskContract


def plan_case(
    *,
    index: int,
    evaluation_set: EvaluationSetName,
    purpose: CasePurpose,
    planner_seed: int,
    contract: TaskContract,
) -> dict[str, Any]:
    settings = contract.generator.settings
    branches = tuple(settings["branches"])
    dtypes = tuple(settings["dtypes"])
    extents = tuple(settings["extents"])
    ranks = tuple(settings.get("ranks", ()))
    if purpose == CasePurpose.PERFORMANCE:
        role = ("small", "nominal", "stress")[index]
        branch = tuple(settings["performance_branches"])[index]
        dtype = dtypes[0]
        extent = extents[index]
        rank = ranks[0] if ranks else None
    else:
        role = None
        if evaluation_set == EvaluationSetName.DEVELOPMENT:
            branch = branches[index % len(branches)]
            dtype = dtypes[index % len(dtypes)]
            extent = extents[index % len(extents)]
            rank = ranks[(index // len(branches)) % len(ranks)] if ranks else None
        else:
            rng = random.Random(planner_seed)
            branch = branches[index if index < len(branches) else rng.randrange(len(branches))]
            dtype = dtypes[index if index < len(dtypes) else rng.randrange(len(dtypes))]
            extent = extents[index if index < len(extents) else rng.randrange(len(extents))]
            rank = ranks[index if index < len(ranks) else rng.randrange(len(ranks))] if ranks else None
    parameters = {"branch": branch, "dtype": dtype, "extent": extent}
    coverage = [
        f"branch:choice_{branches.index(branch)}",
        f"dtype:choice_{dtypes.index(dtype)}",
        f"extent:choice_{extents.index(extent)}",
    ]
    if rank is not None:
        parameters["rank"] = rank
        coverage.append(f"rank:choice_{ranks.index(rank)}")
    return PlannedCaseData(parameters=parameters, coverage=tuple(coverage), role=role).model_dump(mode="python")


def _sample(
    shape: tuple[int, ...], dtype_name: str, generator: torch.Generator,
    device: torch.device, *, positive: bool = False,
) -> torch.Tensor:
    dtype = getattr(torch, dtype_name)
    if dtype == torch.bool:
        value = torch.randint(0, 2, shape, generator=generator, dtype=torch.int64)
    elif dtype in {torch.int32, torch.int64}:
        value = torch.randint(-3, 4, shape, generator=generator, dtype=torch.int64)
    elif dtype.is_complex:
        component = torch.float32 if dtype == torch.complex64 else torch.float64
        value = torch.complex(
            torch.randn(shape, generator=generator, dtype=component),
            torch.randn(shape, generator=generator, dtype=component),
        )
    else:
        sampling = torch.float32 if dtype in {torch.float16, torch.bfloat16} else dtype
        value = torch.randn(shape, generator=generator, dtype=sampling)
    if positive:
        value = value.abs().add(0.25)
    return value.to(device=device, dtype=dtype)


def _pointwise_shape(extent: int, rank: int) -> tuple[int, ...]:
    if rank == 1:
        return (extent * extent,)
    if rank == 2:
        return (extent, extent)
    if rank == 3:
        return (2, extent // 2, extent)
    if rank == 4:
        return (2, 2, extent // 2, extent // 2)
    raise ValueError(f"Unsupported pointwise rank {rank}")


def _reduction_shape(extent: int, rank: int, *, singleton: bool = False) -> tuple[int, ...]:
    shape = (4, extent, max(4, extent // 2)) if rank == 3 else (2, 2, extent, max(4, extent // 2))
    if singleton:
        shape = (*shape[:-2], 1, shape[-1])
    return shape


def generate_case(
    *, case: CaseSpec, contract: TaskContract, device: torch.device,
) -> list[Any]:
    op = contract.task_id
    branch = str(case.parameters["branch"])
    dtype = str(case.parameters["dtype"])
    n = int(case.parameters["extent"])
    rank = int(case.parameters.get("rank", 2))
    generator = cpu_generator(case.input_seed)

    def tensor(shape: tuple[int, ...], *, positive: bool = False, dtype_override: str | None = None) -> torch.Tensor:
        return _sample(shape, dtype_override or dtype, generator, device, positive=positive)

    if op == "001_AddMM":
        k = max(8, n // 2)
        return [tensor((n,)), tensor((n, k)), tensor((k, n))]
    if op == "002_BAddBMM":
        batch, width = max(2, n // 8), max(8, n // 2)
        addend = tensor((1, 1, width)).expand(batch, 1, width)
        return [addend, tensor((batch, width, width)), tensor((batch, width, width))]
    if op == "003_MM":
        k = max(8, n // 2)
        return [tensor((n, k)), tensor((k, n))]
    if op == "004_BMM":
        batch, width = max(2, n // 16), max(8, n // 2)
        return [tensor((batch, width, width)), tensor((batch, width, width))]
    if op == "005_SumReduction":
        x = tensor(_reduction_shape(n, rank, singleton=branch == "singleton_middle_keep"))
        dim_keep = {
            "global": (None, False), "last_drop": (-1, False),
            "last_keep": (-1, True), "first_drop": (0, False),
            "middle_drop": (1, False), "last_two_drop": ((-2, -1), False),
            "singleton_middle_keep": (-2, True),
        }
        dim, keep = dim_keep[branch]
        return [x, dim, keep]
    if op in {"006_GELU__none", "006_GELU__tanh", "007_Exp", "010_SiLU",
              "023_Sqrt", "024_Rsqrt", "025_Cos", "026_Sin", "027_Log",
              "028_Reciprocal"}:
        positive = op in {"023_Sqrt", "024_Rsqrt", "027_Log", "028_Reciprocal"} and dtype != "complex64"
        return [tensor(_pointwise_shape(n, rank), positive=positive)]
    if op == "008_MeanReduction":
        x = tensor(_reduction_shape(n, rank))
        dim_keep = {
            "last_keep": (-1, True), "first_drop": (0, False),
            "middle_drop": (1, False), "global": (None, False),
        }
        dim, keep = dim_keep[branch]
        return [x, dim, keep]
    if op == "009_BatchNorm":
        channels = max(8, min(64, n // 2))
        affine = not branch.startswith("no_affine")
        eps = {
            "affine_eps_1e_minus_3": 1e-3,
            "affine_eps_1e_minus_5": 1e-5,
            "no_affine_eps_6p1e_minus_5": 6.1e-5,
            "affine_eps_1e_minus_4_momentum_0p01": 1e-4,
        }[branch]
        momentum = 0.01 if branch.endswith("momentum_0p01") else 0.1
        shape = (2 * n, channels) if rank == 2 else (2, channels, n)
        return [
            tensor(shape),
            tensor((channels,)) if affine else None,
            tensor((channels,)) if affine else None,
            tensor((channels,)), tensor((channels,), positive=True),
            False, momentum, eps,
        ]
    if op == "011_FullyConnectedTensorProduct__diffdock":
        return [tensor((n, 118)), tensor((n, 9)), tensor((n, 4164))]
    if op == "011_FullyConnectedTensorProduct__mace":
        return [tensor((n, 384)), tensor((n, 2))]
    if op == "012_Pow":
        shape = _pointwise_shape(n, 2)
        if branch == "scalar_square":
            return [tensor(shape), 2]
        if branch == "scalar_inverse_sqrt":
            return [tensor(shape, positive=True), -0.5]
        if branch == "scalar_cube":
            return [tensor(shape), 3]
        if branch.startswith("tensor_exponent_"):
            exponent = int(branch.rpartition("_")[2])
            return [tensor(shape, positive=True), torch.tensor(exponent, device=device, dtype=torch.int32)]
        return [torch.tensor(2.0, device=device, dtype=getattr(torch, dtype)),
                torch.linspace(3, 8, n, device=device, dtype=getattr(torch, dtype))]
    if op == "013_MaxReduction__value":
        shape = _pointwise_shape(n, rank)
        return [tensor(shape)]
    if op == "013_MaxReduction__value_index":
        shape = (n, n) if rank == 2 else (2, n, n)
        return [tensor(shape), -1, branch == "axis_keep"]
    if op == "014_LinalgVectorNorm":
        shape = (n, n) if rank == 2 else (2, n, n)
        return [tensor(shape), 2, -1, branch == "last_keep"]
    if op == "015_Norm":
        return [tensor((n, n)), 2]
    if op == "016_ScatterSum":
        rows = 10 * n
        index = (torch.arange(rows, dtype=torch.int64) % 10).to(device)
        return [tensor((rows, 32)), index]
    if op == "017_ScatterSoftmax":
        rows = 12 * n
        index = (torch.arange(rows, dtype=torch.int64) % 12).to(device)
        return [tensor((rows, 4)), index]
    if op == "018_LayerNorm":
        shape = (n, n) if rank == 2 else ((2, n, n) if rank == 3 else (2, 2, n, n))
        eps = {
            "affine_eps_1e_minus_5": 1e-5,
            "affine_eps_1e_minus_3": 1e-3,
            "affine_eps_1e_minus_12": 1e-12,
            "affine_eps_1e_minus_4": 1e-4,
            "weight_only_eps_1e_minus_5": 1e-5,
        }[branch]
        bias = None if branch.startswith("weight_only") else tensor((n,))
        return [tensor(shape), (n,), tensor((n,)), bias, eps]
    if op == "019_Softmax":
        shape = (2, n, n) if rank == 3 else (2, 2, n, n)
        dim = {"last": -1, "middle": 1, "first": 0}[branch]
        return [tensor(shape), dim]
    if op == "020_Convolution":
        channels = 16 if n <= 128 else (32 if n <= 512 else 64)
        depthwise = branch.startswith("depthwise")
        kernel, padding = {
            "pointwise": (1, 0),
            "full_valid_k5": (5, 0),
            "full_valid_k9": (9, 0),
            "full_same_k5": (5, 2),
            "full_same_k13": (13, 6),
            "depthwise_bias_k3": (3, 2),
            "depthwise_bias_k4": (4, 3),
            "depthwise_no_bias_k3": (3, 2),
        }[branch]
        weight = tensor((channels, 1 if depthwise else channels, kernel))
        bias = None if branch.startswith("depthwise_no_bias") else tensor((channels,))
        return [tensor((2, channels, n)), weight, bias, 1, padding, 1, channels if depthwise else 1]
    if op == "021_VarReduction":
        dim = (1, 2) if branch == "last_two_population" else -1
        correction = 1 if branch == "last_sample" else 0
        return [tensor((4, n, max(4, n // 4))), dim, correction]
    if op == "022_FFTRealToComplex":
        shape = (n, 512) if rank == 2 else (n, 2, 512)
        return [tensor(shape), (-1,)]
    if op == "029_ArgmaxReduction":
        return [tensor((n, n) if rank == 2 else (2, n, n)), -1]
    if op == "030_AmaxReduction":
        shape = (n, n) if rank == 2 else (2, n, n)
        return [tensor(shape)] if branch == "global" else [tensor(shape), -1, True]
    if op == "031_FFTComplexToReal":
        shape = (n, 257) if rank == 2 else (n, 2, 257)
        return [tensor(shape), (-1,)]
    if op == "032_Cdist":
        return [tensor((2, n, 3)), tensor((2, n + 3, 3)), 2]
    if op == "033_CrossProduct":
        return [tensor((2, n, 3)), tensor((2, n, 3))]
    raise ValueError(f"No Level-1 generator for {op}")


def validate_case(*, inputs: tuple[Any, ...], case: CaseSpec, contract: TaskContract) -> None:
    op = contract.task_id
    branch = case.parameters["branch"]
    settings = contract.generator.settings
    if branch not in settings["branches"]:
        raise ValueError(f"Unknown {op} branch: {branch}")
    if case.parameters["dtype"] not in settings["dtypes"]:
        raise ValueError(f"Unsupported {op} dtype")
    tensors = [value for value in inputs if torch.is_tensor(value)]
    if not tensors or any(value.numel() == 0 or not bool(torch.isfinite(value).all()) for value in tensors):
        raise ValueError("Level-1 inputs must have finite, nonempty tensor leaves")
    primary = tensors[0]
    if str(primary.dtype).removeprefix("torch.") != case.parameters["dtype"]:
        raise ValueError("Primary tensor dtype differs from the case plan")
    if op in {"001_AddMM", "003_MM", "004_BMM", "002_BAddBMM"}:
        left, right = inputs[-2:]
        if left.shape[-1] != right.shape[-2] or left.dtype != right.dtype:
            raise ValueError("Matmul inner dimensions or dtypes differ")
    if op == "020_Convolution":
        x, weight, bias, stride, padding, dilation, groups = inputs
        if x.shape[1] != weight.shape[1] * groups or weight.shape[0] % groups:
            raise ValueError("Convolution channel/group relationship is invalid")
        if bias is not None and bias.shape != (weight.shape[0],):
            raise ValueError("Convolution bias shape is invalid")
        if min(stride, dilation) <= 0 or padding < 0:
            raise ValueError("Convolution scalar parameters are invalid")
    if op in {"016_ScatterSum", "017_ScatterSoftmax"}:
        if inputs[0].shape[0] != inputs[1].shape[0] or inputs[1].dtype != torch.int64:
            raise ValueError("Scatter index and feature rows differ")
    if op == "018_LayerNorm":
        x, normalized_shape, weight, bias, _ = inputs
        if x.shape[-1:] != normalized_shape or weight.shape != normalized_shape:
            raise ValueError("LayerNorm affine shape differs from normalized width")
        if bias is not None and bias.shape != normalized_shape:
            raise ValueError("LayerNorm bias shape differs from normalized width")
    if op == "032_Cdist" and inputs[0].shape[0] != inputs[1].shape[0]:
        raise ValueError("Cdist batch dimensions differ")
