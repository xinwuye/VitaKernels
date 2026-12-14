"""Deterministic fresh-input schedules for performance evaluation."""

from __future__ import annotations

import hashlib
import hmac
from dataclasses import dataclass
from enum import Enum

from vitakernels.evaluation.schema import CasePurpose, CaseSpec, PerformanceProfile


class PerformanceInvocationMode(str, Enum):
    WARMUP = "warmup"
    SCORED = "scored"
    GUARD = "guard"


class PerformanceExecutionOrder(str, Enum):
    REFERENCE_THEN_CANDIDATE = "reference_then_candidate"
    CANDIDATE_THEN_REFERENCE = "candidate_then_reference"


@dataclass(frozen=True)
class PerformanceInvocation:
    ordinal: int
    mode: PerformanceInvocationMode
    mode_index: int
    forward_cases: tuple[CaseSpec, ...]
    execution_order: PerformanceExecutionOrder
    guard_case_index: int | None = None

    @property
    def case(self) -> CaseSpec:
        """Stable invocation identity retained for worker authentication."""
        return self.forward_cases[0]

    @property
    def forward_count(self) -> int:
        return len(self.forward_cases)


@dataclass(frozen=True)
class PerformanceSchedule:
    schedule_seed: int
    acquisition_index: int
    group_id: str
    invocations: tuple[PerformanceInvocation, ...]
    digest: str

    @property
    def input_seeds(self) -> tuple[int, ...]:
        return tuple(
            case.input_seed
            for invocation in self.invocations
            for case in invocation.forward_cases
        )


def _derive_input_seed(case: CaseSpec, phase: str, index: int) -> int:
    payload = (
        "vitakernels-performance-input-v1\0"
        f"{case.case_id}\0{case.input_seed}\0{phase}\0{index}"
    ).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") & ((1 << 63) - 1)


def _schedule_rank(
    schedule_seed: int,
    case: CaseSpec,
    mode: PerformanceInvocationMode,
    index: int,
) -> bytes:
    key = schedule_seed.to_bytes(8, "big", signed=False)
    message = (f"{case.case_id}\0{case.input_seed}\0{mode.value}\0{index}").encode(
        "utf-8"
    )
    return hmac.new(key, message, hashlib.sha256).digest()


def _acquisition_seed(
    schedule_seed: int,
    case: CaseSpec,
    acquisition_index: int,
) -> int:
    payload = (
        "vitakernels-performance-acquisition-v1\0"
        f"{schedule_seed}\0{case.case_id}\0{acquisition_index}"
    ).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") & ((1 << 63) - 1)


def _derived_case(
    source: CaseSpec,
    phase: str,
    index: int,
) -> CaseSpec:
    return source.model_copy(
        update={
            "case_id": f"{source.case_id}/invocation-{phase}-{index:03d}",
            "input_seed": _derive_input_seed(source, phase, index),
            "coverage": source.coverage + ("performance_invocation:fresh",),
        }
    )


def derive_performance_case(
    source: CaseSpec,
    *,
    namespace: str,
    index: int,
) -> CaseSpec:
    """Derive one replayable fresh-input case outside a scored schedule."""
    if not namespace or any(character.isspace() for character in namespace):
        raise ValueError(
            "Performance case namespaces must be non-empty and whitespace-free"
        )
    if index < 0:
        raise ValueError("Performance case indices must be non-negative")
    return _derived_case(source, namespace, index)


def _execution_orders(
    ordered: list[tuple[PerformanceInvocationMode, int]],
    *,
    schedule_seed: int,
    case: CaseSpec,
    acquisition_index: int,
    policy: str,
) -> dict[int, PerformanceExecutionOrder]:
    if policy == "reference_then_candidate":
        return {
            ordinal: PerformanceExecutionOrder.REFERENCE_THEN_CANDIDATE
            for ordinal in range(len(ordered))
        }
    if policy != "seeded_balanced_per_mode":
        raise ValueError(f"Unsupported paired execution-order policy: {policy!r}")

    assignments: dict[int, PerformanceExecutionOrder] = {}
    for mode in PerformanceInvocationMode:
        members = [
            ordinal
            for ordinal, (observed_mode, _) in enumerate(ordered)
            if observed_mode == mode
        ]
        ranked = sorted(
            members,
            key=lambda ordinal: _schedule_rank(
                schedule_seed,
                case,
                mode,
                ordered[ordinal][1] + 10_000 * (acquisition_index + 1),
            ),
        )
        candidate_first_count = len(ranked) // 2
        if len(ranked) % 2 and acquisition_index % 2 == 1:
            candidate_first_count += 1
        candidate_first = set(ranked[:candidate_first_count])
        for ordinal in members:
            assignments[ordinal] = (
                PerformanceExecutionOrder.CANDIDATE_THEN_REFERENCE
                if ordinal in candidate_first
                else PerformanceExecutionOrder.REFERENCE_THEN_CANDIDATE
            )
    return assignments


def build_performance_schedule(
    case: CaseSpec,
    profile: PerformanceProfile,
    *,
    guard_runs: int,
    schedule_seed: int,
    forwards_per_window: int = 1,
    acquisition_index: int = 0,
    paired_execution_order: str = "reference_then_candidate",
    forbidden_input_seeds: set[int] | frozenset[int] = frozenset(),
) -> PerformanceSchedule:
    """Build a replayable schedule without reusing any concrete input seed."""
    if case.purpose != CasePurpose.PERFORMANCE:
        raise ValueError("Performance schedules require a performance case")
    if guard_runs <= 0:
        raise ValueError("guard_runs must be positive")
    if forwards_per_window <= 0:
        raise ValueError("forwards_per_window must be positive")
    if acquisition_index < 0:
        raise ValueError("acquisition_index must be non-negative")
    if schedule_seed < 0 or schedule_seed >= 2**63:
        raise ValueError("schedule_seed must be a non-negative signed 63-bit integer")

    legacy_single_forward = (
        forwards_per_window == 1
        and acquisition_index == 0
        and paired_execution_order == "reference_then_candidate"
    )
    effective_schedule_seed = (
        schedule_seed
        if legacy_single_forward
        else _acquisition_seed(schedule_seed, case, acquisition_index)
    )

    warmups = [
        (PerformanceInvocationMode.WARMUP, index)
        for index in range(profile.warmup_runs)
    ]
    measured = [
        (PerformanceInvocationMode.SCORED, index)
        for index in range(profile.measurement_runs)
    ] + [(PerformanceInvocationMode.GUARD, index) for index in range(guard_runs)]
    measured.sort(
        key=lambda item: _schedule_rank(
            effective_schedule_seed,
            case,
            item[0],
            item[1],
        )
    )
    ordered = warmups + measured
    execution_orders = _execution_orders(
        ordered,
        schedule_seed=effective_schedule_seed,
        case=case,
        acquisition_index=acquisition_index,
        policy=paired_execution_order,
    )

    invocations: list[PerformanceInvocation] = []
    observed_seeds = set(forbidden_input_seeds)
    for ordinal, (mode, mode_index) in enumerate(ordered):
        forward_cases: list[CaseSpec] = []
        for forward_index in range(forwards_per_window):
            if legacy_single_forward:
                if mode == PerformanceInvocationMode.WARMUP:
                    seed_phase = "warmup"
                    seed_index = mode_index
                else:
                    seed_phase = "measured"
                    seed_index = ordinal - len(warmups)
                invocation_case = _derived_case(case, seed_phase, seed_index)
            else:
                invocation_case = _derived_case(
                    case,
                    f"acquisition-{acquisition_index:02d}-window-{ordinal:03d}",
                    forward_index,
                )
            if invocation_case.input_seed in observed_seeds:
                raise RuntimeError(
                    "Performance input-seed derivation collided with another test case"
                )
            observed_seeds.add(invocation_case.input_seed)
            forward_cases.append(invocation_case)
        guard_case_index = None
        if mode == PerformanceInvocationMode.GUARD:
            guard_digest = _schedule_rank(
                effective_schedule_seed,
                case,
                mode,
                mode_index + 20_000 * (acquisition_index + 1),
            )
            guard_case_index = int.from_bytes(guard_digest[:8], "big") % (
                forwards_per_window
            )
        invocations.append(
            PerformanceInvocation(
                ordinal=ordinal,
                mode=mode,
                mode_index=mode_index,
                forward_cases=tuple(forward_cases),
                execution_order=execution_orders[ordinal],
                guard_case_index=guard_case_index,
            )
        )

    if legacy_single_forward:
        digest_payload = "\n".join(
            (
                f"{invocation.ordinal}:{invocation.mode.value}:"
                f"{invocation.mode_index}:{invocation.case.input_seed}"
            )
            for invocation in invocations
        ).encode("ascii")
    else:
        digest_payload = "\n".join(
            (
                f"{invocation.ordinal}:{invocation.mode.value}:"
                f"{invocation.mode_index}:{invocation.execution_order.value}:"
                f"{invocation.guard_case_index}:"
                + ",".join(
                    str(forward_case.input_seed)
                    for forward_case in invocation.forward_cases
                )
            )
            for invocation in invocations
        ).encode("ascii")
    digest = hashlib.sha256(digest_payload).hexdigest()
    return PerformanceSchedule(
        schedule_seed=effective_schedule_seed,
        acquisition_index=acquisition_index,
        group_id=f"{case.case_id}/acquisition-{acquisition_index:02d}",
        invocations=tuple(invocations),
        digest=digest,
    )
