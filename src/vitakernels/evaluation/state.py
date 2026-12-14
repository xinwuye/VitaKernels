"""Strict reference-to-candidate parameter-state synchronization."""

from __future__ import annotations

import hashlib
import io
from typing import Any

import torch

from vitakernels.evaluation.schema import EvaluationStateSpec, ParameterSynchronizationPolicy


def apply_reference_evaluation_state(
    model: torch.nn.Module,
    evaluation_state: EvaluationStateSpec,
    *,
    init_seed: int,
) -> tuple[str, ...]:
    """Apply explicit nondegenerate evaluation-state overrides to the reference.

    The task source remains untouched. The resulting state is subsequently copied
    to the candidate with strict state-dict synchronization.
    """
    if not evaluation_state.parameter_overrides:
        return ()

    parameters = dict(model.named_parameters(remove_duplicate=False))
    applied: list[str] = []
    with torch.no_grad():
        for override in evaluation_state.parameter_overrides:
            if override.path not in parameters:
                raise RuntimeError(
                    "Evaluation-state override does not name an exact parameter: "
                    f"{override.path!r}"
                )
            parameter = parameters[override.path]
            if not parameter.is_floating_point():
                raise RuntimeError(
                    f"Evaluation-state override {override.path!r} requires a "
                    "floating-point parameter"
                )
            if override.method == "constant":
                parameter.fill_(override.value)
            elif override.method == "xavier_uniform":
                if parameter.ndim < 2:
                    raise RuntimeError(
                        f"xavier_uniform override {override.path!r} requires a "
                        "rank-two or higher parameter"
                    )
                seed = _parameter_override_seed(
                    init_seed,
                    override.seed_offset,
                    override.path,
                )
                cuda_devices = (
                    [parameter.device.index]
                    if parameter.device.type == "cuda"
                    and parameter.device.index is not None
                    else []
                )
                with torch.random.fork_rng(devices=cuda_devices, enabled=True):
                    torch.manual_seed(seed)
                    torch.nn.init.xavier_uniform_(parameter)
            elif override.method == "uniform":
                seed = _parameter_override_seed(
                    init_seed,
                    override.seed_offset,
                    override.path,
                )
                cuda_devices = (
                    [parameter.device.index]
                    if parameter.device.type == "cuda"
                    and parameter.device.index is not None
                    else []
                )
                with torch.random.fork_rng(devices=cuda_devices, enabled=True):
                    torch.manual_seed(seed)
                    parameter.uniform_(override.minimum, override.maximum)
            else:  # pragma: no cover - schema validation makes this unreachable.
                raise ValueError(
                    f"Unsupported evaluation-state override method: {override.method!r}"
                )
            applied.append(override.path)
    return tuple(applied)


def _parameter_override_seed(init_seed: int, seed_offset: int, path: str) -> int:
    payload = f"{init_seed}:{seed_offset}:{path}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], byteorder="big") % (2**63 - 1)


def synchronize_candidate_state(
    reference_state: dict[str, Any],
    candidate_model: torch.nn.Module,
    policy: ParameterSynchronizationPolicy,
) -> None:
    """Strictly copy and verify all parameters and persistent buffers."""
    if policy.method != "strict_state_dict":
        raise ValueError(
            f"Unsupported parameter synchronization method: {policy.method!r}"
        )
    candidate_state_before = candidate_model.state_dict()
    reference_keys = set(reference_state)
    candidate_keys = set(candidate_state_before)
    if reference_keys != candidate_keys:
        missing = sorted(reference_keys - candidate_keys)
        unexpected = sorted(candidate_keys - reference_keys)
        raise RuntimeError(
            "Candidate state schema does not match the reference; "
            f"missing={missing}, unexpected={unexpected}"
        )

    for key, reference_value in reference_state.items():
        _validate_state_value_schema(
            key,
            reference_value,
            candidate_state_before[key],
        )

    candidate_model.load_state_dict(reference_state, strict=True)
    candidate_state_after = candidate_model.state_dict()
    if set(candidate_state_after) != reference_keys:
        raise RuntimeError(
            "Candidate state schema changed during strict synchronization"
        )
    for key, reference_value in reference_state.items():
        candidate_value = candidate_state_after[key]
        _validate_state_value_schema(key, reference_value, candidate_value)
        if not _state_values_equal(reference_value, candidate_value):
            raise RuntimeError(
                f"Candidate state value mismatch after strict load at {key!r}"
            )


def synchronize_candidate_model_state(
    reference_model: torch.nn.Module,
    candidate_model: torch.nn.Module,
    policy: ParameterSynchronizationPolicy,
) -> None:
    synchronize_candidate_state(reference_model.state_dict(), candidate_model, policy)


def _validate_state_value_schema(key: str, reference: Any, candidate: Any) -> None:
    if torch.is_tensor(reference) or torch.is_tensor(candidate):
        if not torch.is_tensor(reference) or not torch.is_tensor(candidate):
            raise RuntimeError(
                f"Candidate state type mismatch at {key!r}: "
                f"{type(candidate).__name__} != {type(reference).__name__}"
            )
        if reference.shape != candidate.shape:
            raise RuntimeError(
                f"Candidate state shape mismatch at {key!r}: "
                f"{tuple(candidate.shape)} != {tuple(reference.shape)}"
            )
        if reference.dtype != candidate.dtype:
            raise RuntimeError(
                f"Candidate state dtype mismatch at {key!r}: "
                f"{candidate.dtype} != {reference.dtype}"
            )
        return
    if type(reference) is not type(candidate):
        raise RuntimeError(
            f"Candidate extra-state type mismatch at {key!r}: "
            f"{type(candidate).__name__} != {type(reference).__name__}"
        )
    if isinstance(reference, dict):
        if reference.keys() != candidate.keys():
            raise RuntimeError(f"Candidate extra-state keys mismatch at {key!r}")
        for child_key in reference:
            _validate_state_value_schema(
                f"{key}[{child_key!r}]",
                reference[child_key],
                candidate[child_key],
            )
    elif isinstance(reference, (list, tuple)):
        if len(reference) != len(candidate):
            raise RuntimeError(f"Candidate extra-state length mismatch at {key!r}")
        for index, (left, right) in enumerate(zip(reference, candidate, strict=True)):
            _validate_state_value_schema(f"{key}[{index}]", left, right)


def _state_values_equal(reference: Any, candidate: Any) -> bool:
    if torch.is_tensor(reference):
        if not torch.is_tensor(candidate):
            return False
        candidate_on_reference_device = candidate.detach().to(reference.device)
        if reference.is_floating_point() or reference.is_complex():
            equal_values = reference == candidate_on_reference_device
            matching_nans = torch.isnan(reference) & torch.isnan(
                candidate_on_reference_device
            )
            return bool((equal_values | matching_nans).all())
        return torch.equal(reference, candidate_on_reference_device)
    if type(reference) is not type(candidate):
        return False
    if isinstance(reference, io.BytesIO):
        return reference.getvalue() == candidate.getvalue()
    if isinstance(reference, dict):
        return reference.keys() == candidate.keys() and all(
            _state_values_equal(reference[key], candidate[key]) for key in reference
        )
    if isinstance(reference, (list, tuple)):
        return len(reference) == len(candidate) and all(
            _state_values_equal(left, right)
            for left, right in zip(reference, candidate, strict=True)
        )
    equal = reference == candidate
    return isinstance(equal, bool) and equal
