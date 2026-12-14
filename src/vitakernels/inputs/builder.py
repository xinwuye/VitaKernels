"""Deterministic construction of fixed-size case packs from task planners."""

from __future__ import annotations

import hashlib
import hmac
from pathlib import Path

from vitakernels.evaluation.io import canonical_digest, load_protocol
from vitakernels.inputs.planning import validate_case_pack
from vitakernels.evaluation.runtime import load_module
from vitakernels.evaluation.schema import (
    CasePurpose,
    CasePack,
    CaseSpec,
    EvaluationSetName,
    EvaluationProtocol,
    PlannedCaseData,
    TaskCasePlan,
    TaskContract,
)
from vitakernels.evaluation.suite import (
    SuiteDefinition,
    discover_suite_contracts,
    normalized_task_directory,
)


MINIMUM_SEED_KEY_BYTES = 32


def _derive_seed(seed_key: bytes, namespace: str) -> int:
    digest = hmac.new(seed_key, namespace.encode("utf-8"), hashlib.sha256).digest()
    return int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)


def _case_count(
    evaluation_set: EvaluationSetName,
    purpose: CasePurpose,
    protocol: EvaluationProtocol,
) -> int:
    policy = getattr(protocol.evaluation_sets, evaluation_set.value)
    return getattr(policy, f"{purpose.value}_case_count")


def _init_group(index: int, purpose: CasePurpose, protocol: EvaluationProtocol) -> int:
    if purpose == CasePurpose.CORRECTNESS:
        return index // protocol.correctness.cases_per_initialization
    return 0


def _case_layout(
    evaluation_set: EvaluationSetName, protocol: EvaluationProtocol
) -> tuple[tuple[CasePurpose, int], ...]:
    layout: list[tuple[CasePurpose, int]] = []
    for purpose in CasePurpose:
        layout.extend(
            (purpose, index)
            for index in range(_case_count(evaluation_set, purpose, protocol))
        )
    return tuple(layout)


def _build_task_plan(
    task_id: str,
    task_dir: Path,
    contract: TaskContract,
    protocol: EvaluationProtocol,
    evaluation_set: EvaluationSetName,
    seed_key: bytes,
) -> TaskCasePlan:
    generator_module = load_module(
        task_dir / contract.generator.module, role="generator_plan"
    )
    planner = getattr(generator_module, contract.generator.plan_function, None)
    if not callable(planner):
        raise AttributeError(
            f"Generator for {task_id} lacks callable {contract.generator.plan_function!r}"
        )

    cases: list[CaseSpec] = []
    for purpose, index in _case_layout(evaluation_set, protocol):
        namespace = f"{evaluation_set.value}/{purpose.value}/{task_id}/{index}"
        planner_seed = _derive_seed(seed_key, f"{namespace}/planner")
        planned_raw = planner(
            index=index,
            evaluation_set=evaluation_set,
            purpose=purpose,
            planner_seed=planner_seed,
            contract=contract,
        )
        planned = PlannedCaseData.model_validate(planned_raw)
        expected_role = None
        if purpose == CasePurpose.PERFORMANCE:
            expected_role = protocol.performance.case_roles[index]
            if planned.role != expected_role:
                raise ValueError(
                    f"Planner for {task_id} returned role {planned.role!r} at index {index}; "
                    f"expected {expected_role!r}"
                )
        elif planned.role is not None:
            raise ValueError(f"Non-performance planner for {task_id} returned a role")

        init_group = _init_group(index, purpose, protocol)
        case_suffix = (
            f"{purpose.value}-{expected_role}"
            if expected_role is not None
            else f"{purpose.value}-{index:03d}"
        )
        cases.append(
            CaseSpec(
                case_id=f"{evaluation_set.value}-{case_suffix}",
                evaluation_set=evaluation_set,
                purpose=purpose,
                input_seed=_derive_seed(seed_key, f"{namespace}/input"),
                init_seed=_derive_seed(
                    seed_key,
                    f"{evaluation_set.value}/{purpose.value}/{task_id}/init/{init_group}",
                ),
                parameters=planned.parameters,
                coverage=planned.coverage,
                role=expected_role,
            )
        )

    return TaskCasePlan(
        task_id=task_id,
        contract_digest=canonical_digest(contract),
        generator_version=contract.generator.version,
        cases=tuple(cases),
    )


def build_suite_case_pack(
    suite: SuiteDefinition,
    *,
    evaluation_set: EvaluationSetName,
    seed_key: bytes,
    pack_id: str,
) -> CasePack:
    """Build a case pack for a declared suite, independent of task layout."""
    if len(seed_key) < MINIMUM_SEED_KEY_BYTES:
        raise ValueError(
            f"Case-pack seed key must contain at least {MINIMUM_SEED_KEY_BYTES} bytes"
        )
    protocol = load_protocol(suite.protocol_path)
    contracts, tasks = discover_suite_contracts(suite)
    plans: list[TaskCasePlan] = []
    for task_id in sorted(contracts):
        with normalized_task_directory(tasks[task_id]) as task_directory:
            plans.append(
                _build_task_plan(
                    task_id,
                    task_directory,
                    contracts[task_id],
                    protocol,
                    evaluation_set,
                    seed_key,
                )
            )
    pack = CasePack(
        schema_version=2,
        protocol_id=protocol.protocol_id,
        evaluation_set=evaluation_set,
        pack_id=pack_id,
        tasks=tuple(plans),
    )
    validate_case_pack(pack, contracts, protocol)
    return pack
