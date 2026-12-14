"""Validation for fixed-size development and final-evaluation case packs."""

from __future__ import annotations

from collections import Counter
from typing import Any

from vitakernels.evaluation.io import canonical_digest
from vitakernels.evaluation.schema import (
    CasePurpose,
    CasePack,
    ControlSpec,
    ControlStatus,
    DomainKind,
    EvaluationSetName,
    EvaluationProtocol,
    TaskCasePlan,
    TaskContract,
)


def _value_in_domain(control: ControlSpec, value: Any) -> bool:
    domain = control.domain
    if domain is None:
        raise RuntimeError(f"Control {control.name} has no domain")
    if domain.kind == DomainKind.INTEGER and (
        isinstance(value, bool) or not isinstance(value, int)
    ):
        return False
    if domain.kind == DomainKind.FLOAT and (
        isinstance(value, bool) or not isinstance(value, (int, float))
    ):
        return False
    if domain.kind == DomainKind.BOOLEAN and not isinstance(value, bool):
        return False
    if domain.choices is not None and value not in domain.choices:
        return False
    if domain.minimum is not None and value < domain.minimum:
        return False
    if domain.maximum is not None and value > domain.maximum:
        return False
    if value in domain.exclusions:
        return False
    return True


def _set_policy(evaluation_set: EvaluationSetName, protocol: EvaluationProtocol) -> Any:
    return getattr(protocol.evaluation_sets, evaluation_set.value)


def validate_task_case_plan(
    plan: TaskCasePlan,
    contract: TaskContract,
    protocol: EvaluationProtocol,
) -> None:
    contract.assert_release_ready()
    if plan.task_id != contract.task_id:
        raise ValueError(
            f"Task plan ID {plan.task_id!r} does not match contract {contract.task_id!r}"
        )
    expected_digest = canonical_digest(contract)
    if plan.contract_digest != expected_digest:
        raise ValueError(
            f"Contract digest mismatch for {contract.task_id}: "
            f"expected {expected_digest}, got {plan.contract_digest}"
        )
    if plan.generator_version != contract.generator.version:
        raise ValueError(
            f"Generator version mismatch for {contract.task_id}: "
            f"expected {contract.generator.version}, got {plan.generator_version}"
        )

    evaluation_set = plan.cases[0].evaluation_set
    set_policy = _set_policy(evaluation_set, protocol)
    expected_count = set_policy.case_count
    if len(plan.cases) != expected_count:
        raise ValueError(
            f"Case count mismatch for {contract.task_id}/{evaluation_set.value}: "
            f"expected {expected_count}, got {len(plan.cases)}"
        )

    correctness_cases = [
        case for case in plan.cases if case.purpose == CasePurpose.CORRECTNESS
    ]
    performance_cases = [
        case for case in plan.cases if case.purpose == CasePurpose.PERFORMANCE
    ]
    if len(correctness_cases) != set_policy.correctness_case_count:
        raise ValueError(
            f"Correctness case count mismatch for {contract.task_id}/"
            f"{evaluation_set.value}: expected {set_policy.correctness_case_count}, "
            f"got {len(correctness_cases)}"
        )
    if len(performance_cases) != set_policy.performance_case_count:
        raise ValueError(
            f"Performance case count mismatch for {contract.task_id}/"
            f"{evaluation_set.value}: expected {set_policy.performance_case_count}, "
            f"got {len(performance_cases)}"
        )
    expected_purpose_order = [CasePurpose.CORRECTNESS] * len(correctness_cases) + [
        CasePurpose.PERFORMANCE
    ] * len(performance_cases)
    if [case.purpose for case in plan.cases] != expected_purpose_order:
        raise ValueError(
            f"{contract.task_id}/{evaluation_set.value} cases must place "
            "correctness cases before performance cases"
        )

    variable_controls = {
        control.name: control
        for control in contract.controls
        if control.status == ControlStatus.VARIABLE
    }
    expected_parameters = set(variable_controls)
    correctness_coverage: set[str] = set()
    identities: set[tuple[int, int, str]] = set()
    for case in plan.cases:
        actual_parameters = set(case.parameters)
        if actual_parameters != expected_parameters:
            missing = sorted(expected_parameters - actual_parameters)
            extra = sorted(actual_parameters - expected_parameters)
            raise ValueError(
                f"Case {case.case_id} parameters do not match variable controls; "
                f"missing={missing}, extra={extra}"
            )
        for name, value in case.parameters.items():
            if not _value_in_domain(variable_controls[name], value):
                raise ValueError(
                    f"Case {case.case_id} has out-of-contract value for {name}: {value!r}"
                )
        if case.purpose == CasePurpose.CORRECTNESS:
            correctness_coverage.update(case.coverage)
        identity = (
            case.input_seed,
            case.init_seed,
            repr(sorted(case.parameters.items())),
        )
        if identity in identities:
            raise ValueError(
                f"Duplicate concrete case identity in {contract.task_id}: {case.case_id}"
            )
        identities.add(identity)

    required_coverage = {
        f"{control.name}:{label}"
        for control in variable_controls.values()
        for label in (
            control.required_coverage
            if evaluation_set == EvaluationSetName.DEVELOPMENT
            else control.final_required_coverage or control.required_coverage
        )
    }
    missing_coverage = sorted(required_coverage - correctness_coverage)
    if missing_coverage:
        raise ValueError(
            f"Missing required correctness coverage for {contract.task_id}: "
            f"{missing_coverage}"
        )

    expected_group_size = protocol.correctness.cases_per_initialization
    seed_counts = Counter(case.init_seed for case in correctness_cases)
    expected_seed_count = len(correctness_cases) // expected_group_size
    if len(seed_counts) != expected_seed_count:
        raise ValueError(
            f"{contract.task_id}/{evaluation_set.value} must use "
            f"{expected_seed_count} correctness initialization seeds, "
            f"got {len(seed_counts)}"
        )
    invalid_counts = {
        seed: count
        for seed, count in seed_counts.items()
        if count != expected_group_size
    }
    if invalid_counts:
        raise ValueError(
            f"Each correctness initialization seed must occur "
            f"{expected_group_size} times: {invalid_counts}"
        )

    if performance_cases:
        roles = [case.role for case in performance_cases]
        if roles != list(protocol.performance.case_roles):
            raise ValueError(
                f"Performance roles for {contract.task_id} must be "
                f"{list(protocol.performance.case_roles)!r}, got {roles!r}"
            )


def validate_case_pack(
    pack: CasePack,
    contracts: dict[str, TaskContract],
    protocol: EvaluationProtocol,
) -> None:
    if pack.protocol_id != protocol.protocol_id:
        raise ValueError(
            f"Case pack protocol mismatch: expected {protocol.protocol_id!r}, got {pack.protocol_id!r}"
        )
    expected_tasks = set(contracts)
    actual_tasks = {task.task_id for task in pack.tasks}
    if actual_tasks != expected_tasks:
        raise ValueError(
            f"Case pack task set mismatch: missing={sorted(expected_tasks - actual_tasks)}, "
            f"extra={sorted(actual_tasks - expected_tasks)}"
        )
    for task in pack.tasks:
        validate_task_case_plan(task, contracts[task.task_id], protocol)


def assert_case_packs_disjoint(first: CasePack, second: CasePack) -> None:
    if first.evaluation_set == second.evaluation_set:
        raise ValueError("Disjointness audit requires two different evaluation sets")
    first_identities = {
        (
            task.task_id,
            case.input_seed,
            case.init_seed,
            repr(sorted(case.parameters.items())),
        )
        for task in first.tasks
        for case in task.cases
    }
    second_identities = {
        (
            task.task_id,
            case.input_seed,
            case.init_seed,
            repr(sorted(case.parameters.items())),
        )
        for task in second.tasks
        for case in task.cases
    }
    overlap = first_identities & second_identities
    if overlap:
        raise ValueError(f"Case packs overlap in {len(overlap)} concrete cases")

    first_input_seeds = {
        (task.task_id, case.input_seed) for task in first.tasks for case in task.cases
    }
    second_input_seeds = {
        (task.task_id, case.input_seed) for task in second.tasks for case in task.cases
    }
    input_seed_overlap = first_input_seeds & second_input_seeds
    if input_seed_overlap:
        raise ValueError(
            f"Case packs reuse {len(input_seed_overlap)} task-local input seeds"
        )

    first_init_seeds = {
        (task.task_id, case.init_seed) for task in first.tasks for case in task.cases
    }
    second_init_seeds = {
        (task.task_id, case.init_seed) for task in second.tasks for case in task.cases
    }
    init_seed_overlap = first_init_seeds & second_init_seeds
    if init_seed_overlap:
        raise ValueError(
            f"Case packs reuse {len(init_seed_overlap)} task-local initialization seeds"
        )
