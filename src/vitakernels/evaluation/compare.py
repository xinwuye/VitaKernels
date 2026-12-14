"""Structure-aware output comparison for complete-model tasks."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch

from vitakernels.evaluation.schema import EvaluationProtocol, OutputLeafSpec, OutputSpec, OutputStructure
from vitakernels.inputs.shapes import validate_output_shapes


@dataclass(frozen=True)
class LeafComparison:
    path: str
    passed: bool
    reason: str | None
    max_absolute_error: float | None = None
    max_relative_error: float | None = None
    max_tolerance_ratio: float | None = None


@dataclass(frozen=True)
class OutputComparison:
    passed: bool
    leaves: tuple[LeafComparison, ...]


class OutputStructureError(RuntimeError):
    pass


def flatten_output(value: Any, path: str = "$") -> list[tuple[str, Any]]:
    if torch.is_tensor(value) or isinstance(
        value, (str, bytes, int, float, bool, type(None))
    ):
        return [(path, value)]
    if isinstance(value, dict):
        flattened: list[tuple[str, Any]] = []
        for key in sorted(value, key=lambda item: repr(item)):
            flattened.extend(flatten_output(value[key], f"{path}[{key!r}]"))
        return flattened
    if isinstance(value, tuple):
        flattened = []
        for index, item in enumerate(value):
            flattened.extend(flatten_output(item, f"{path}[{index}]"))
        return flattened
    if isinstance(value, list):
        flattened = []
        for index, item in enumerate(value):
            flattened.extend(flatten_output(item, f"{path}[{index}]"))
        return flattened
    if hasattr(value, "_asdict"):
        return flatten_output(value._asdict(), path)
    raise OutputStructureError(
        f"Unsupported output leaf/container at {path}: {type(value).__name__}"
    )


def _tolerance_for(
    tensor: torch.Tensor,
    leaf_spec: OutputLeafSpec,
    protocol: EvaluationProtocol,
) -> tuple[float, float]:
    dtype_name = str(tensor.dtype).removeprefix("torch.")
    dtype_override = leaf_spec.tolerances_by_dtype.get(dtype_name)
    if dtype_override is not None:
        return dtype_override.atol, dtype_override.rtol
    if leaf_spec.atol is not None or leaf_spec.rtol is not None:
        if leaf_spec.atol is None or leaf_spec.rtol is None:
            raise RuntimeError(
                f"Output leaf {leaf_spec.path} must override both atol and rtol"
            )
        return leaf_spec.atol, leaf_spec.rtol
    if dtype_name not in protocol.tolerances:
        raise RuntimeError(f"No default tolerance registered for dtype {dtype_name}")
    tolerance = protocol.tolerances[dtype_name]
    return tolerance.atol, tolerance.rtol


def _reference_scaled_isclose(
    reference: torch.Tensor,
    candidate: torch.Tensor,
    *,
    atol: float,
    rtol: float,
    equal_nan: bool,
) -> tuple[bool, torch.Tensor, torch.Tensor]:
    """Evaluate the published error formula with the reference as scale."""
    absolute_error = torch.abs(candidate - reference)
    allowed_error = atol + rtol * torch.abs(reference)
    finite_pairs = torch.isfinite(reference) & torch.isfinite(candidate)
    close = finite_pairs & (absolute_error <= allowed_error)

    if equal_nan:
        close = close | (torch.isnan(reference) & torch.isnan(candidate))
    close = close | (
        torch.isinf(reference)
        & torch.isinf(candidate)
        & (reference == candidate)
    )
    return bool(close.all()), absolute_error, allowed_error


def _compare_tensor(
    path: str,
    reference: torch.Tensor,
    candidate: torch.Tensor,
    leaf_spec: OutputLeafSpec,
    protocol: EvaluationProtocol,
) -> LeafComparison:
    if reference.shape != candidate.shape:
        return LeafComparison(
            path,
            False,
            f"shape mismatch: {tuple(reference.shape)} != {tuple(candidate.shape)}",
        )
    if reference.dtype != candidate.dtype:
        return LeafComparison(
            path, False, f"dtype mismatch: {reference.dtype} != {candidate.dtype}"
        )

    declared_dtype = leaf_spec.dtype.removeprefix("torch.")
    actual_dtype = str(reference.dtype).removeprefix("torch.")
    declared_dtypes = set(leaf_spec.dtypes or (declared_dtype,))
    if actual_dtype not in declared_dtypes:
        raise RuntimeError(
            f"Reference output at {path} violates contract dtype: {actual_dtype} not in {sorted(declared_dtypes)}"
        )

    if reference.dtype == torch.bool or not (
        reference.is_floating_point() or reference.is_complex()
    ):
        passed = torch.equal(reference, candidate)
        return LeafComparison(
            path, passed, None if passed else "integer/boolean values differ"
        )

    reference_finite = torch.isfinite(reference)
    candidate_finite = torch.isfinite(candidate)
    if not leaf_spec.allow_nonfinite:
        if not bool(reference_finite.all()):
            raise RuntimeError(f"Reference output contains non-finite values at {path}")
        if not bool(candidate_finite.all()):
            return LeafComparison(
                path, False, "candidate output contains non-finite values"
            )
    elif not torch.equal(reference_finite, candidate_finite):
        return LeafComparison(path, False, "non-finite pattern differs")

    atol, rtol = _tolerance_for(reference, leaf_spec, protocol)
    passed, absolute, allowed = _reference_scaled_isclose(
        reference,
        candidate,
        atol=atol,
        rtol=rtol,
        equal_nan=leaf_spec.allow_nonfinite,
    )
    max_absolute = float(absolute.max().item()) if absolute.numel() else 0.0
    reference_abs = torch.abs(reference)
    denominator = torch.maximum(reference_abs, torch.full_like(reference_abs, atol))
    relative = absolute / denominator
    max_relative = float(relative.max().item()) if relative.numel() else 0.0
    tolerance_denominator = torch.maximum(
        allowed, torch.full_like(allowed, torch.finfo(allowed.dtype).tiny)
    )
    tolerance_ratio = absolute / tolerance_denominator
    max_tolerance_ratio = (
        float(tolerance_ratio.max().item()) if tolerance_ratio.numel() else 0.0
    )
    if not math.isfinite(max_absolute):
        max_absolute = float("inf")
    if not math.isfinite(max_relative):
        max_relative = float("inf")
    if not math.isfinite(max_tolerance_ratio):
        max_tolerance_ratio = float("inf")
    return LeafComparison(
        path,
        bool(passed),
        None if passed else f"floating values differ beyond atol={atol}, rtol={rtol}",
        max_absolute,
        max_relative,
        max_tolerance_ratio,
    )


def compare_outputs(
    reference: Any,
    candidate: Any,
    output_spec: OutputSpec,
    protocol: EvaluationProtocol,
    *,
    dimensions: dict[str, int] | None = None,
) -> OutputComparison:
    expected_container = {
        OutputStructure.TENSOR: torch.Tensor,
        OutputStructure.TUPLE: tuple,
        OutputStructure.LIST: list,
        OutputStructure.DICT: dict,
    }.get(output_spec.structure)
    if expected_container is not None and not isinstance(reference, expected_container):
        raise RuntimeError(
            f"Reference output container violates contract: expected {output_spec.structure.value}, "
            f"got {type(reference).__name__}"
        )
    if expected_container is not None and not isinstance(candidate, expected_container):
        return OutputComparison(
            passed=False,
            leaves=(
                LeafComparison(
                    path="$",
                    passed=False,
                    reason=(
                        f"candidate output container mismatch: expected "
                        f"{output_spec.structure.value}, got {type(candidate).__name__}"
                    ),
                ),
            ),
        )

    reference_leaves = flatten_output(reference)
    candidate_leaves = flatten_output(candidate)
    if dimensions is not None:
        validate_output_shapes(reference_leaves, output_spec, dimensions)
    reference_paths = [path for path, _ in reference_leaves]
    candidate_paths = [path for path, _ in candidate_leaves]
    if reference_paths != candidate_paths:
        return OutputComparison(
            passed=False,
            leaves=(
                LeafComparison(
                    path="$",
                    passed=False,
                    reason=f"output structure mismatch: {reference_paths!r} != {candidate_paths!r}",
                ),
            ),
        )

    contract_by_path = {leaf.path: leaf for leaf in output_spec.leaves}
    if set(reference_paths) != set(contract_by_path):
        raise RuntimeError(
            "Reference output structure violates contract: "
            f"actual paths {reference_paths!r}, declared paths {sorted(contract_by_path)!r}"
        )

    comparisons: list[LeafComparison] = []
    for (path, reference_leaf), (_, candidate_leaf) in zip(
        reference_leaves,
        candidate_leaves,
        strict=True,
    ):
        if torch.is_tensor(reference_leaf):
            if not torch.is_tensor(candidate_leaf):
                comparisons.append(
                    LeafComparison(path, False, "candidate leaf is not a tensor")
                )
                continue
            comparisons.append(
                _compare_tensor(
                    path,
                    reference_leaf,
                    candidate_leaf,
                    contract_by_path[path],
                    protocol,
                )
            )
        else:
            passed = (
                type(reference_leaf) is type(candidate_leaf)
                and reference_leaf == candidate_leaf
            )
            comparisons.append(
                LeafComparison(path, passed, None if passed else "scalar leaf differs")
            )
    return OutputComparison(
        passed=all(comparison.passed for comparison in comparisons),
        leaves=tuple(comparisons),
    )
