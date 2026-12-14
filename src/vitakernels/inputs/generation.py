"""Shared deterministic primitives for task-specific input generators."""

from __future__ import annotations

import math
import random
from typing import Any, Sequence

import torch

from vitakernels.evaluation.schema import (
    CasePurpose,
    CaseSpec,
    ControlSpec,
    ControlStatus,
    DomainKind,
    PlannedCaseData,
    EvaluationSetName,
    TaskContract,
)


def cpu_generator(seed: int) -> torch.Generator:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    return generator


def randn(
    shape: Sequence[int],
    *,
    generator: torch.Generator,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    mean: float = 0.0,
    std: float = 1.0,
) -> torch.Tensor:
    value = torch.randn(tuple(shape), generator=generator, dtype=dtype, device="cpu")
    value = value.mul(std).add(mean)
    return value.to(device=device)


def rand(
    shape: Sequence[int],
    *,
    generator: torch.Generator,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    low: float = 0.0,
    high: float = 1.0,
) -> torch.Tensor:
    value = torch.rand(tuple(shape), generator=generator, dtype=dtype, device="cpu")
    value = value.mul(high - low).add(low)
    return value.to(device=device)


def randint(
    low: int,
    high: int,
    shape: Sequence[int],
    *,
    generator: torch.Generator,
    device: torch.device,
    dtype: torch.dtype = torch.int64,
) -> torch.Tensor:
    return torch.randint(
        low,
        high,
        tuple(shape),
        generator=generator,
        dtype=dtype,
        device="cpu",
    ).to(device=device)


def bernoulli_mask(
    shape: Sequence[int],
    *,
    probability_true: float,
    generator: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    if not 0.0 <= probability_true <= 1.0:
        raise ValueError(
            f"Bernoulli probability must be in [0, 1], got {probability_true}"
        )
    samples = torch.rand(tuple(shape), generator=generator, device="cpu")
    return samples.lt(probability_true).to(device=device)


def fixed_or_case_value(
    contract: TaskContract, case: CaseSpec, control_name: str
) -> Any:
    matches = [control for control in contract.controls if control.name == control_name]
    if len(matches) != 1:
        raise KeyError(
            f"Expected exactly one control named {control_name!r}, found {len(matches)}"
        )
    control = matches[0]
    if control.status == ControlStatus.VARIABLE:
        if control_name not in case.parameters:
            raise KeyError(
                f"Case {case.case_id} is missing variable control {control_name!r}"
            )
        return case.parameters[control_name]
    if control.status == ControlStatus.FIXED:
        return control.fixed_value
    raise ValueError(f"Control {control_name!r} is not applicable to this task")


def require_tensor(
    value: Any,
    *,
    name: str,
    shape: Sequence[int] | None = None,
    dtype: torch.dtype | None = None,
    device_type: str = "cuda",
    finite: bool = True,
) -> torch.Tensor:
    if not torch.is_tensor(value):
        raise TypeError(f"{name} must be a tensor, got {type(value).__name__}")
    if shape is not None and tuple(value.shape) != tuple(shape):
        raise ValueError(
            f"{name} shape must be {tuple(shape)}, got {tuple(value.shape)}"
        )
    if dtype is not None and value.dtype != dtype:
        raise TypeError(f"{name} dtype must be {dtype}, got {value.dtype}")
    if value.device.type != device_type:
        raise ValueError(f"{name} must be on {device_type}, got {value.device}")
    if (
        finite
        and (value.is_floating_point() or value.is_complex())
        and not bool(torch.isfinite(value).all())
    ):
        raise ValueError(f"{name} contains non-finite values")
    return value


def require_integer_range(
    value: torch.Tensor, *, name: str, minimum: int, maximum: int
) -> None:
    if value.numel() == 0:
        raise ValueError(f"{name} cannot be empty")
    observed_min = int(value.min().item())
    observed_max = int(value.max().item())
    if observed_min < minimum or observed_max > maximum:
        raise ValueError(
            f"{name} values must be in [{minimum}, {maximum}], got [{observed_min}, {observed_max}]"
        )


def bidirectional_chain_edges(node_count: int, *, device: torch.device) -> torch.Tensor:
    if node_count < 2:
        raise ValueError("A bidirectional chain requires at least two nodes")
    source = torch.arange(node_count - 1, dtype=torch.int64, device=device)
    target = source + 1
    return torch.cat(
        [torch.stack([source, target], dim=0), torch.stack([target, source], dim=0)],
        dim=1,
    )


def complete_directed_edges(
    node_count: int,
    *,
    device: torch.device,
    include_self: bool = False,
) -> torch.Tensor:
    if node_count < 1:
        raise ValueError("node_count must be positive")
    row, column = torch.meshgrid(
        torch.arange(node_count, dtype=torch.int64, device=device),
        torch.arange(node_count, dtype=torch.int64, device=device),
        indexing="ij",
    )
    if include_self:
        mask = torch.ones_like(row, dtype=torch.bool)
    else:
        mask = row != column
    return torch.stack([row[mask], column[mask]], dim=0)


def right_padding_mask(
    batch_size: int,
    length: int,
    *,
    padding_fraction: float,
    device: torch.device,
) -> torch.Tensor:
    if not 0.0 <= padding_fraction < 1.0:
        raise ValueError("padding_fraction must be in [0, 1)")
    valid_length = max(1, length - int(round(length * padding_fraction)))
    positions = torch.arange(length, device=device).unsqueeze(0)
    per_batch = torch.arange(batch_size, device=device).remainder(2).unsqueeze(1)
    lengths = torch.clamp(valid_length - per_batch, min=1)
    return positions >= lengths


def _control_offset(name: str, width: int) -> int:
    if width <= 1:
        return 0
    mixed = 0
    for character in name.encode("utf-8"):
        mixed = ((mixed * 131) ^ character) & ((1 << 64) - 1)
    return mixed % width


def _numeric_interior(control: ControlSpec, rng: random.Random) -> int | float:
    domain = control.domain
    if domain is None or domain.minimum is None or domain.maximum is None:
        raise ValueError(f"Numeric control {control.name} lacks bounded domain")
    if domain.kind == DomainKind.INTEGER:
        low = int(domain.minimum)
        high = int(domain.maximum)
        if high - low < 2:
            return int(control.nominal)
        candidates = [
            value for value in range(low + 1, high) if value not in domain.exclusions
        ]
        if not candidates:
            return int(control.nominal)
        return candidates[rng.randrange(len(candidates))]
    low = float(domain.minimum)
    high = float(domain.maximum)
    return low + (high - low) * (0.1 + 0.8 * rng.random())


def _non_aligned_integer(control: ControlSpec, rng: random.Random) -> int:
    domain = control.domain
    if domain is None or domain.minimum is None or domain.maximum is None:
        raise ValueError(f"Control {control.name} lacks integer bounds")
    candidates = [
        value
        for value in range(int(domain.minimum), int(domain.maximum) + 1)
        if value not in domain.exclusions
        and all(value % alignment != 0 for alignment in (8, 16, 32))
    ]
    if not candidates:
        raise ValueError(f"Control {control.name} has no legal non-aligned value")
    return candidates[rng.randrange(len(candidates))]


def _value_for_label(control: ControlSpec, label: str, rng: random.Random) -> Any:
    domain = control.domain
    if domain is None:
        raise ValueError(f"Variable control {control.name} has no domain")
    if label == "minimum":
        if domain.minimum is None:
            raise ValueError(f"Control {control.name} has no minimum")
        return domain.minimum
    if label == "maximum":
        if domain.maximum is None:
            raise ValueError(f"Control {control.name} has no maximum")
        return domain.maximum
    if label == "nominal":
        return control.nominal
    if label == "interior":
        return _numeric_interior(control, rng)
    if label == "non_aligned":
        if domain.kind != DomainKind.INTEGER:
            raise ValueError(
                f"non_aligned coverage requires integer control, got {control.name}"
            )
        return _non_aligned_integer(control, rng)
    if domain.choices is not None:
        if label in domain.choices:
            return label
        choice_labels = [str(choice) for choice in domain.choices]
        if label in choice_labels:
            return domain.choices[choice_labels.index(label)]
        if label.startswith("choice_"):
            index = int(label.removeprefix("choice_"))
            return domain.choices[index]
    raise ValueError(f"Unsupported coverage label {label!r} for control {control.name}")


def _performance_value(control: ControlSpec, role: str) -> Any:
    domain = control.domain
    if domain is None:
        raise ValueError(f"Variable control {control.name} has no domain")
    if role == "small":
        if domain.minimum is not None:
            return domain.minimum
        return domain.choices[0]
    if role == "stress":
        if domain.maximum is not None:
            return domain.maximum
        return domain.choices[-1]
    if role == "nominal":
        return control.nominal
    raise ValueError(f"Unknown performance role: {role}")


def plan_from_contract(
    *,
    index: int,
    evaluation_set: EvaluationSetName,
    purpose: CasePurpose,
    planner_seed: int,
    contract: TaskContract,
    performance_role: str | None = None,
    overrides: dict[str, Any] | None = None,
) -> PlannedCaseData:
    rng = random.Random(planner_seed)
    parameters: dict[str, Any] = {}
    coverage: list[str] = []
    for control in contract.controls:
        if control.status != ControlStatus.VARIABLE:
            continue
        if purpose == CasePurpose.PERFORMANCE:
            if performance_role is None:
                raise ValueError("Performance planning requires a role")
            value = _performance_value(control, performance_role)
            coverage.append(f"{control.name}:{performance_role}")
        else:
            labels = control.required_coverage
            offset = _control_offset(control.name, len(labels))
            label = labels[(index + offset) % len(labels)]
            value = _value_for_label(control, label, rng)
            coverage.append(f"{control.name}:{label}")
        parameters[control.name] = value

    if overrides:
        unknown = set(overrides) - set(parameters)
        if unknown:
            raise KeyError(
                f"Planner overrides unknown variable controls: {sorted(unknown)}"
            )
        parameters.update(overrides)
    return PlannedCaseData(
        parameters=parameters,
        coverage=tuple(coverage),
        role=performance_role,
    )


def normalize_vectors(
    value: torch.Tensor, *, dim: int = -1, epsilon: float = 1.0e-8
) -> torch.Tensor:
    norm = torch.linalg.vector_norm(value, dim=dim, keepdim=True).clamp_min(epsilon)
    return value / norm


def assert_no_duplicate_edges(
    edge_index: torch.Tensor,
    *,
    name: str,
    device_type: str | None = None,
) -> None:
    if not torch.is_tensor(edge_index):
        raise TypeError(f"{name} must be a tensor, got {type(edge_index).__name__}")
    require_tensor(
        edge_index,
        name=name,
        dtype=torch.int64,
        device_type=device_type or edge_index.device.type,
        finite=False,
    )
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError(
            f"{name} must have shape [2, E], got {tuple(edge_index.shape)}"
        )
    edges = edge_index.transpose(0, 1)
    if torch.unique(edges, dim=0).shape[0] != edges.shape[0]:
        raise ValueError(f"{name} contains duplicate directed edges")


def require_probability(
    value: float, *, name: str, upper_inclusive: bool = True
) -> None:
    upper_ok = value <= 1.0 if upper_inclusive else value < 1.0
    if value < 0.0 or not upper_ok or not math.isfinite(value):
        boundary = "[0, 1]" if upper_inclusive else "[0, 1)"
        raise ValueError(f"{name} must be in {boundary}, got {value}")
