"""Correctness and performance evaluation over committed benchmark case plans."""

from __future__ import annotations

import copy
import gc
import math
import secrets
import statistics
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from vitakernels.sandbox.candidate_worker import CandidateExecutionError, CandidateWorker, CandidateWorkerCrashError
from vitakernels.evaluation.compare import OutputComparison, compare_outputs
from vitakernels.evaluation.graph_transport import clone_dgl_graph, is_dgl_graph
from vitakernels.sandbox.ipc import WorkerProtocolError, _select_reconstruction_stride
from vitakernels.evaluation.native_timer import NativeTimer, load_native_timer
from vitakernels.evaluation.performance import (
    PerformanceExecutionOrder,
    PerformanceInvocationMode,
    PerformanceSchedule,
    build_performance_schedule,
    derive_performance_case,
)
from vitakernels.inputs.planning import validate_task_case_plan
from vitakernels.evaluation.runtime import (
    LocalModuleNamespace,
    assert_cloned_tensor_storage_is_disjoint,
    clone_inputs,
    generate_validated_inputs,
    instantiate_reference_model,
    iter_tensor_leaves,
    load_task_and_generator,
    set_reproducible_seed,
)
from vitakernels.evaluation.schema import (
    CasePurpose,
    CaseSpec,
    EvaluationSetName,
    EvaluationProtocol,
    TaskCasePlan,
    TaskContract,
)
from vitakernels.inputs.shapes import bind_and_validate_input_dimensions
from vitakernels.evaluation.state import apply_reference_evaluation_state


@dataclass(frozen=True)
class TimingSummary:
    mean_ms: float
    std_ms: float
    median_ms: float
    minimum_ms: float
    maximum_ms: float
    repetitions: int
    coefficient_of_variation: float


@dataclass(frozen=True)
class _PerformanceCalibration:
    forwards_per_window: int
    warmup_runs: int
    measurement_runs: int
    forwards_per_probe: int
    target_duration_ms: float
    maximum_forwards_per_window: int
    measured_per_forward_ms: tuple[float, ...]
    median_per_forward_ms: float | None
    input_seeds: tuple[int, ...]


@dataclass(frozen=True)
class _ReferencePerformanceResult:
    elapsed_ms: float | None
    output_metadata: Any | None
    frozen_output: Any | None
    dimensions: dict[str, int]


def _snapshot_output(value: Any) -> Any:
    if torch.is_tensor(value):
        return value.detach().to(device="cpu").clone()
    if isinstance(value, dict):
        return {key: _snapshot_output(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_snapshot_output(item) for item in value)
    if isinstance(value, list):
        return [_snapshot_output(item) for item in value]
    if isinstance(value, (str, bytes, int, float, bool, type(None))):
        return value
    raise TypeError(f"Unsupported model output type: {type(value).__name__}")


def _release_case_resources(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()


def _candidate_error_details(error: CandidateExecutionError) -> dict[str, Any]:
    details = {
        "type": error.error_type,
        "message": str(error),
        "traceback": error.worker_traceback,
    }
    if isinstance(error, CandidateWorkerCrashError):
        details.update({
            "failure_kind": error.failure_kind,
            "classification_id": error.classification_id,
            "worker_terminated": True,
            "worker_diagnostics": error.worker_diagnostics,
        })
    return details


def _candidate_left_cuda_capture_active(error: CandidateExecutionError) -> bool:
    evidence = f"{error}\n{error.worker_traceback}"
    return (
        error.error_type == "builtins.RuntimeError"
        and "captures_underway.size() == 0" in evidence
        and "CUDACachingAllocator.cpp" in evidence
    )


def _run_forward(
    model: torch.nn.Module,
    inputs: tuple[Any, ...],
    device: torch.device,
    namespace: LocalModuleNamespace,
    timer: NativeTimer,
) -> Any:
    with namespace.activated():
        with torch.inference_mode():
            output = model(*inputs)
        timer.synchronize(device)
        return _snapshot_output(output)


def _comparison_payload(comparison: OutputComparison) -> dict[str, Any]:
    return {
        "passed": comparison.passed,
        "leaves": [asdict(leaf) for leaf in comparison.leaves],
    }


def _clone_isolated_inputs(
    inputs: tuple[Any, ...], count: int
) -> list[tuple[Any, ...]]:
    clones = [clone_inputs(inputs) for _ in range(count)]
    for clone in clones:
        assert_cloned_tensor_storage_is_disjoint(inputs, clone)
    for first_index in range(len(clones)):
        for second_index in range(first_index + 1, len(clones)):
            assert_cloned_tensor_storage_is_disjoint(
                clones[first_index],
                clones[second_index],
            )
    return clones


def _stage_tensor_on_cpu(value: torch.Tensor) -> torch.Tensor:
    logical = value.detach().to(device="cpu")
    reconstruction_stride = _select_reconstruction_stride(
        value.dtype,
        list(value.shape),
        list(value.stride()),
    )
    staged = torch.empty_strided(
        value.shape,
        reconstruction_stride,
        dtype=value.dtype,
        device="cpu",
    )
    staged.copy_(logical)
    return staged


def _stage_inputs_for_worker(inputs: tuple[Any, ...]) -> tuple[Any, ...]:
    object_memo: dict[int, Any] = {}

    def stage(value: Any) -> Any:
        if torch.is_tensor(value):
            object_id = id(value)
            if object_id not in object_memo:
                object_memo[object_id] = _stage_tensor_on_cpu(value)
            return object_memo[object_id]
        if is_dgl_graph(value):
            object_id = id(value)
            if object_id not in object_memo:
                object_memo[object_id] = clone_dgl_graph(value).to(device="cpu")
            return object_memo[object_id]
        if isinstance(value, tuple):
            return tuple(stage(item) for item in value)
        if isinstance(value, list):
            return [stage(item) for item in value]
        if isinstance(value, dict):
            return {key: stage(item) for key, item in value.items()}
        if isinstance(value, (str, bytes, int, float, bool, torch.dtype, type(None))):
            return value
        raise TypeError(
            f"Unsupported performance input type for CPU staging: {type(value).__name__}"
        )

    staged = stage(inputs)
    if not isinstance(staged, tuple):
        raise RuntimeError("CPU staging changed positional input structure")
    return staged


def _stage_state_for_worker(state: dict[str, Any]) -> dict[str, Any]:
    tensor_memo: dict[int, torch.Tensor] = {}

    def stage(value: Any) -> Any:
        if torch.is_tensor(value):
            object_id = id(value)
            if object_id not in tensor_memo:
                tensor_memo[object_id] = _stage_tensor_on_cpu(value)
            return tensor_memo[object_id]
        if isinstance(value, tuple):
            return tuple(stage(item) for item in value)
        if isinstance(value, list):
            return [stage(item) for item in value]
        if isinstance(value, dict):
            return {key: stage(item) for key, item in value.items()}
        return copy.deepcopy(value)

    staged = stage(state)
    if not isinstance(staged, dict) or staged.keys() != state.keys():
        raise RuntimeError("CPU staging changed parameter-state structure")
    non_cpu_tensors = [
        path
        for path, tensor in iter_tensor_leaves(staged)
        if tensor.device.type != "cpu"
    ]
    if non_cpu_tensors:
        raise RuntimeError(
            "Parameter-state CPU staging left non-CPU tensors at "
            + ", ".join(non_cpu_tensors)
        )
    return staged


def _summarize_measurements(
    measurements: list[float], *, repetitions: int
) -> TimingSummary:
    if len(measurements) != repetitions:
        raise RuntimeError("Timing measurement count does not match the protocol")
    if any(not math.isfinite(value) or value <= 0.0 for value in measurements):
        raise RuntimeError("Every timing measurement must be finite and positive")
    mean_ms = statistics.fmean(measurements)
    std_ms = statistics.stdev(measurements) if len(measurements) > 1 else 0.0
    return TimingSummary(
        mean_ms=mean_ms,
        std_ms=std_ms,
        median_ms=statistics.median(measurements),
        minimum_ms=min(measurements),
        maximum_ms=max(measurements),
        repetitions=repetitions,
        coefficient_of_variation=std_ms / mean_ms,
    )


def _run_native_window(
    model: torch.nn.Module,
    input_batches: tuple[tuple[Any, ...], ...],
    *,
    mode: PerformanceInvocationMode,
    guard_case_index: int | None,
    device: torch.device,
    namespace: LocalModuleNamespace,
    timer: NativeTimer,
) -> Any:
    with namespace.activated():
        return timer.execute_window(
            model,
            input_batches,
            mode=mode.value,
            guard_case_index=guard_case_index,
            device=device,
        )


def _timing_model(canonical, task_module, model_type, device):
    if model_type is None:
        return canonical
    # The candidate receives the explicit state. Only the timing adapter may
    # remap parameter names/layouts, and it verifies every tensor after loading.
    native = model_type(*task_module.get_init_inputs()).to(device).eval()
    native.load_canonical_state(canonical.state_dict())
    return native


def _calibrate_performance_case(
    *,
    task_module: Any,
    generator_module: Any,
    contract: TaskContract,
    base_case: CaseSpec,
    protocol: EvaluationProtocol,
    device: torch.device,
    reference_namespace: LocalModuleNamespace,
    timer: NativeTimer,
    forbidden_input_seeds: set[int],
    timing_model_type: type | None = None,
) -> _PerformanceCalibration:
    policy = protocol.performance.measurement_window
    if policy.mode == "single_forward":
        return _PerformanceCalibration(
            forwards_per_window=1,
            warmup_runs=0,
            measurement_runs=0,
            forwards_per_probe=1,
            target_duration_ms=0.0,
            maximum_forwards_per_window=1,
            measured_per_forward_ms=(),
            median_per_forward_ms=None,
            input_seeds=(),
        )

    reference_model, _, _ = _instantiate_reference(
        task_module,
        contract,
        init_seed=base_case.init_seed,
        device=device,
        reference_namespace=reference_namespace,
        capture_worker_arguments=False,
    )
    apply_reference_evaluation_state(
        reference_model,
        contract.evaluation_state,
        init_seed=base_case.init_seed,
    )
    reference_model = _timing_model(reference_model, task_module, timing_model_type, device)
    total_probes = policy.calibration_warmup_runs + policy.calibration_measurement_runs
    calibration_cases = tuple(
        derive_performance_case(
            base_case,
            namespace="window-calibration",
            index=index,
        )
        for index in range(total_probes * policy.calibration_forwards_per_probe)
    )
    calibration_seeds = tuple(case.input_seed for case in calibration_cases)
    if len(set(calibration_seeds)) != len(calibration_seeds) or (
        set(calibration_seeds) & forbidden_input_seeds
    ):
        raise RuntimeError(
            "Performance-window calibration input seeds are not disjoint"
        )

    measurements: list[float] = []
    try:
        for probe_index in range(total_probes):
            input_batches: tuple[tuple[Any, ...], ...] | None = None
            execution: Any | None = None
            try:
                generated_batches: list[tuple[Any, ...]] = []
                probe_start = probe_index * policy.calibration_forwards_per_probe
                probe_cases = calibration_cases[
                    probe_start : probe_start + policy.calibration_forwards_per_probe
                ]
                for calibration_case in probe_cases:
                    with reference_namespace.activated():
                        inputs = generate_validated_inputs(
                            generator_module,
                            contract,
                            calibration_case,
                            device=device,
                        )
                    bind_and_validate_input_dimensions(
                        inputs,
                        contract,
                        calibration_case,
                    )
                    generated_batches.append(inputs)
                input_batches = tuple(
                    reference_model.prepare_inputs(batch) if timing_model_type else batch
                    for batch in generated_batches
                )
                mode = (
                    PerformanceInvocationMode.WARMUP
                    if probe_index < policy.calibration_warmup_runs
                    else PerformanceInvocationMode.SCORED
                )
                execution = _run_native_window(
                    reference_model,
                    input_batches,
                    mode=mode,
                    guard_case_index=None,
                    device=device,
                    namespace=reference_namespace,
                    timer=timer,
                )
                if mode == PerformanceInvocationMode.SCORED:
                    if execution.elapsed_ms is None:
                        raise RuntimeError(
                            "Performance calibration omitted an elapsed time"
                        )
                    measurements.append(execution.elapsed_ms)
            finally:
                input_batches = None
                execution = None
    finally:
        reference_model = None

    median_ms = statistics.median(measurements)
    forwards_per_window = min(
        policy.max_forwards_per_window,
        max(1, math.ceil(policy.target_duration_ms / median_ms)),
    )
    return _PerformanceCalibration(
        forwards_per_window=forwards_per_window,
        warmup_runs=policy.calibration_warmup_runs,
        measurement_runs=policy.calibration_measurement_runs,
        forwards_per_probe=policy.calibration_forwards_per_probe,
        target_duration_ms=policy.target_duration_ms,
        maximum_forwards_per_window=policy.max_forwards_per_window,
        measured_per_forward_ms=tuple(measurements),
        median_per_forward_ms=median_ms,
        input_seeds=calibration_seeds,
    )


def _execute_performance_schedule(
    *,
    reference_model: torch.nn.Module,
    adapt_reference_inputs: bool = False,
    generator_module: Any,
    candidate_worker: CandidateWorker,
    contract: TaskContract,
    base_case: CaseSpec,
    schedule: PerformanceSchedule,
    protocol: EvaluationProtocol,
    device: torch.device,
    reference_namespace: LocalModuleNamespace,
    timer: NativeTimer,
) -> tuple[dict[str, Any], float | None, bool, bool]:
    reference_measurements: list[float] = []
    candidate_measurements: list[float] = []
    guard_results: list[dict[str, Any]] = []
    invocation_records: list[dict[str, Any]] = []
    scored_metadata_passed = True
    reference_results: dict[str, _ReferencePerformanceResult] = {}

    for invocation in schedule.invocations:
        reference_input_batches: tuple[tuple[Any, ...], ...] | None = None
        candidate_input_batches: tuple[tuple[Any, ...], ...] | None = None
        reference_execution: Any | None = None
        reference_guard: Any | None = None
        try:
            generated_batches: list[tuple[Any, ...]] = []
            dimensions_by_forward: list[dict[str, int]] = []
            for forward_case in invocation.forward_cases:
                with reference_namespace.activated():
                    inputs = generate_validated_inputs(
                        generator_module,
                        contract,
                        forward_case,
                        device=device,
                    )
                dimensions_by_forward.append(
                    bind_and_validate_input_dimensions(
                        inputs,
                        contract,
                        forward_case,
                    )
                )
                generated_batches.append(inputs)
            reference_input_batches = tuple(generated_batches)
            candidate_input_batches = tuple(
                _stage_inputs_for_worker(inputs) for inputs in reference_input_batches
            )
            if adapt_reference_inputs:
                reference_input_batches = tuple(
                    reference_model.prepare_inputs(batch) for batch in reference_input_batches
                )

            def run_reference() -> None:
                nonlocal reference_execution, reference_guard
                reference_execution = _run_native_window(
                    reference_model,
                    reference_input_batches,
                    mode=invocation.mode,
                    guard_case_index=invocation.guard_case_index,
                    device=device,
                    namespace=reference_namespace,
                    timer=timer,
                )
                if invocation.mode == PerformanceInvocationMode.GUARD:
                    if reference_execution.frozen_output is None:
                        raise RuntimeError(
                            "Reference guard invocation omitted frozen output"
                        )
                    reference_guard = _snapshot_output(
                        reference_execution.frozen_output
                    )

            def run_candidate() -> None:
                candidate_worker.run_performance_invocation(
                    case_id=base_case.case_id,
                    invocation_id=invocation.case.case_id,
                    mode=invocation.mode,
                    input_batches=candidate_input_batches,
                )

            if (
                invocation.execution_order
                == PerformanceExecutionOrder.REFERENCE_THEN_CANDIDATE
            ):
                run_reference()
                run_candidate()
            else:
                run_candidate()
                run_reference()

            if reference_execution is None:
                raise RuntimeError("Reference performance window did not execute")
            if invocation.mode == PerformanceInvocationMode.GUARD:
                if invocation.guard_case_index is None:
                    raise RuntimeError("Guard window omitted its selected case index")
                dimensions = dimensions_by_forward[invocation.guard_case_index]
            else:
                dimensions = dimensions_by_forward[0]
            reference_results[invocation.case.case_id] = _ReferencePerformanceResult(
                elapsed_ms=reference_execution.elapsed_ms,
                output_metadata=reference_execution.output_metadata,
                frozen_output=reference_guard,
                dimensions=dimensions,
            )
            reference_execution = None
        finally:
            reference_input_batches = None
            candidate_input_batches = None
            reference_execution = None
            reference_guard = None

    candidate_results = candidate_worker.collect_performance_results(
        case_id=base_case.case_id,
        group_id=schedule.group_id,
    )
    expected_invocation_ids = {
        invocation.case.case_id for invocation in schedule.invocations
    }
    if set(candidate_results) != expected_invocation_ids:
        raise WorkerProtocolError(
            "Candidate performance result manifest does not match the schedule"
        )

    for invocation in schedule.invocations:
        invocation_id = invocation.case.case_id
        try:
            reference_result = reference_results.pop(invocation_id)
            candidate_result = candidate_results.pop(invocation_id)
        except KeyError as error:
            raise WorkerProtocolError(
                "Performance result is missing from the authenticated result packet"
            ) from error
        record: dict[str, Any] = {
            "ordinal": invocation.ordinal,
            "invocation_id": invocation_id,
            "mode": invocation.mode.value,
            "input_seed": invocation.case.input_seed,
            "input_seeds": [
                forward_case.input_seed for forward_case in invocation.forward_cases
            ],
            "forwards_per_window": invocation.forward_count,
            "execution_order": invocation.execution_order.value,
        }
        if invocation.mode == PerformanceInvocationMode.WARMUP:
            if any(
                value is not None
                for value in (
                    candidate_result.elapsed_ms,
                    candidate_result.output_metadata,
                    candidate_result.frozen_output,
                )
            ):
                raise WorkerProtocolError(
                    "Authenticated warm-up result contains observable output data"
                )
        elif invocation.mode == PerformanceInvocationMode.SCORED:
            metadata_passed = (
                reference_result.output_metadata == candidate_result.output_metadata
            )
            scored_metadata_passed = scored_metadata_passed and metadata_passed
            if reference_result.elapsed_ms is None:
                raise RuntimeError("Reference scored invocation omitted elapsed time")
            if candidate_result.elapsed_ms is None:
                raise RuntimeError("Candidate scored invocation omitted elapsed time")
            reference_measurements.append(reference_result.elapsed_ms)
            candidate_measurements.append(candidate_result.elapsed_ms)
            record.update(
                {
                    "metadata_passed": metadata_passed,
                    "reference_elapsed_ms": reference_result.elapsed_ms,
                    "candidate_elapsed_ms": candidate_result.elapsed_ms,
                    "reference_window_elapsed_ms": (
                        reference_result.elapsed_ms * invocation.forward_count
                    ),
                    "candidate_window_elapsed_ms": (
                        candidate_result.elapsed_ms * invocation.forward_count
                    ),
                }
            )
            if not metadata_passed:
                record["reference_output_metadata"] = reference_result.output_metadata
                record["candidate_output_metadata"] = candidate_result.output_metadata
        else:
            if candidate_result.frozen_output is None:
                raise RuntimeError("Candidate guard invocation omitted frozen output")
            if reference_result.frozen_output is None:
                raise RuntimeError("Reference guard snapshot is missing")
            comparison = compare_outputs(
                reference_result.frozen_output,
                candidate_result.frozen_output,
                contract.output,
                protocol,
                dimensions=reference_result.dimensions,
            )
            guard_payload = {
                "invocation_id": invocation_id,
                "input_seed": invocation.forward_cases[
                    invocation.guard_case_index
                ].input_seed,
                "comparison": _comparison_payload(comparison),
            }
            guard_results.append(guard_payload)
            record["guard_passed"] = comparison.passed
        invocation_records.append(record)

    if reference_results or candidate_results:
        raise WorkerProtocolError(
            "Performance result packet contains unconsumed invocations"
        )

    profile = protocol.performance.profiles[contract.performance_profile]
    reference_timing = _summarize_measurements(
        reference_measurements,
        repetitions=profile.measurement_runs,
    )
    candidate_timing = _summarize_measurements(
        candidate_measurements,
        repetitions=profile.measurement_runs,
    )
    guards_passed = len(
        guard_results
    ) == protocol.performance.guard_runs_per_case and all(
        item["comparison"]["passed"] for item in guard_results
    )
    eligible = scored_metadata_passed and guards_passed
    cv_threshold = protocol.performance.reacquisition.coefficient_of_variation_threshold
    stability_threshold_met = (
        reference_timing.coefficient_of_variation <= cv_threshold
        and candidate_timing.coefficient_of_variation <= cv_threshold
    )
    speedup = reference_timing.mean_ms / candidate_timing.mean_ms if eligible else None
    payload: dict[str, Any] = {
        "acquisition_index": schedule.acquisition_index,
        "schedule_digest": schedule.digest,
        "warmup_runs": profile.warmup_runs,
        "scored_runs": profile.measurement_runs,
        "guard_runs": protocol.performance.guard_runs_per_case,
        "fresh_input_per_forward": True,
        "forwards_per_window": schedule.invocations[0].forward_count,
        "paired_execution_order": protocol.performance.paired_execution_order,
        "scored_metadata_passed": scored_metadata_passed,
        "guards_passed": guards_passed,
        "eligible": eligible,
        "stability_threshold": cv_threshold,
        "stability_threshold_met": stability_threshold_met,
        "guard_results": guard_results,
        "invocations": invocation_records,
    }
    if eligible:
        payload["timing"] = {
            "reference": asdict(reference_timing),
            "candidate": asdict(candidate_timing),
            "reference_measurements_ms": reference_measurements,
            "candidate_measurements_ms": candidate_measurements,
            "speedup": speedup,
        }
    else:
        payload["performance_rejection"] = (
            "scored_output_metadata_mismatch"
            if not scored_metadata_passed
            else "guard_numerical_parity_failed"
        )
    return payload, speedup, eligible, stability_threshold_met


def _load_reference_modules(
    task_dir: str | Path,
    contract: TaskContract,
    *,
    module_load_seed: int,
) -> tuple[Any, Any, LocalModuleNamespace]:
    set_reproducible_seed(module_load_seed)
    task_directory = Path(task_dir).resolve()
    task_module, generator_module = load_task_and_generator(task_directory, contract)
    reference_roots = [task_directory]
    if (task_directory / "bundle").is_dir():
        reference_roots.append(task_directory / "bundle")
    reference_namespace = LocalModuleNamespace.capture_current(*reference_roots)
    return task_module, generator_module, reference_namespace


def _instantiate_reference(
    task_module: Any,
    contract: TaskContract,
    *,
    init_seed: int,
    device: torch.device,
    reference_namespace: LocalModuleNamespace,
    capture_worker_arguments: bool,
) -> tuple[torch.nn.Module, tuple[Any, ...], Any]:
    with reference_namespace.activated():
        return instantiate_reference_model(
            task_module,
            contract,
            init_seed=init_seed,
            device=device,
            capture_worker_arguments=capture_worker_arguments,
        )


def _evaluate_case(
    *,
    task_module: Any,
    generator_module: Any,
    candidate_worker: CandidateWorker,
    contract: TaskContract,
    case: CaseSpec,
    protocol: EvaluationProtocol,
    device: torch.device,
    reference_namespace: LocalModuleNamespace,
    timer: NativeTimer,
    performance_schedules: tuple[PerformanceSchedule, ...] | None = None,
    performance_calibration: _PerformanceCalibration | None = None,
    timing_model_type: type | None = None,
    trusted_initialization_function: str | None = None,
    strict_infrastructure_boundary: bool = False,
) -> tuple[dict[str, Any], float | None]:
    if isinstance(getattr(candidate_worker, "terminal_error", None), CandidateWorkerCrashError):
        return {
            "case_id": case.case_id,
            "purpose": case.purpose.value,
            "role": case.role,
            "passed": False,
            "skipped": "candidate_worker_terminated",
        }, None
    reference_model, init_arguments, constructor_rng_state = _instantiate_reference(
        task_module,
        contract,
        init_seed=case.init_seed,
        device=device,
        reference_namespace=reference_namespace,
        capture_worker_arguments=trusted_initialization_function is None,
    )
    applied_state_overrides = apply_reference_evaluation_state(
        reference_model,
        contract.evaluation_state,
        init_seed=case.init_seed,
    )
    reference_state = _stage_state_for_worker(reference_model.state_dict())
    with reference_namespace.activated():
        inputs = generate_validated_inputs(
            generator_module,
            contract,
            case,
            device=device,
        )
    dimensions = bind_and_validate_input_dimensions(inputs, contract, case)
    reference_first_inputs, reference_second_inputs = _clone_isolated_inputs(inputs, 2)
    candidate_first_inputs = _stage_inputs_for_worker(inputs)
    candidate_second_inputs = _stage_inputs_for_worker(inputs)
    assert_cloned_tensor_storage_is_disjoint(
        candidate_first_inputs,
        candidate_second_inputs,
    )

    reference_first = _run_forward(
        reference_model,
        reference_first_inputs,
        device,
        reference_namespace,
        timer,
    )
    reference_second = _run_forward(
        reference_model,
        reference_second_inputs,
        device,
        reference_namespace,
        timer,
    )
    reference_determinism = compare_outputs(
        reference_first,
        reference_second,
        contract.output,
        protocol,
        dimensions=dimensions,
    )
    if not reference_determinism.passed:
        raise RuntimeError(
            f"Reference forward is not deterministic for {contract.task_id}/{case.case_id}"
        )

    result: dict[str, Any] = {
        "case_id": case.case_id,
        "purpose": case.purpose.value,
        "input_seed": case.input_seed,
        "init_seed": case.init_seed,
        "parameters": case.parameters,
        "evaluation_state_overrides": list(applied_state_overrides),
        "coverage": list(case.coverage),
        "role": case.role,
        "passed": False,
    }
    speedup: float | None = None
    candidate_prepared = False
    try:
        candidate_first, candidate_second = candidate_worker.run_case(
            case_id=case.case_id,
            init_seed=case.init_seed,
            init_arguments=(
                () if trusted_initialization_function is not None else init_arguments
            ),
            constructor_rng_state=constructor_rng_state,
            reference_state=reference_state,
            first_inputs=candidate_first_inputs,
            second_inputs=candidate_second_inputs,
        )
        candidate_prepared = True
        parity = compare_outputs(
            reference_first,
            candidate_first,
            contract.output,
            protocol,
            dimensions=dimensions,
        )
        result["parity"] = _comparison_payload(parity)
        if parity.passed:
            candidate_determinism = compare_outputs(
                candidate_first,
                candidate_second,
                contract.output,
                protocol,
                dimensions=dimensions,
            )
            result["candidate_determinism"] = _comparison_payload(candidate_determinism)
            result["passed"] = candidate_determinism.passed
        else:
            # A rejected candidate output is not a trusted contract reference.
            result["candidate_determinism"] = {
                "passed": False,
                "skipped": "reference_parity_failed",
                "leaves": [],
            }

        if case.purpose == CasePurpose.PERFORMANCE and result["passed"]:
            if not performance_schedules or performance_calibration is None:
                raise RuntimeError(
                    "Performance case is missing its invocation schedule"
                )
            reference_model = _timing_model(reference_model, task_module, timing_model_type, device)
            acquisition_history: list[dict[str, Any]] = []
            selected_performance: dict[str, Any] | None = None
            selected_speedup: float | None = None
            selected_eligible = False
            for schedule in performance_schedules:
                performance, attempt_speedup, eligible, stable = (
                    _execute_performance_schedule(
                        reference_model=reference_model,
                        adapt_reference_inputs=timing_model_type is not None,
                        generator_module=generator_module,
                        candidate_worker=candidate_worker,
                        contract=contract,
                        base_case=case,
                        schedule=schedule,
                        protocol=protocol,
                        device=device,
                        reference_namespace=reference_namespace,
                        timer=timer,
                    )
                )
                acquisition_history.append(
                    {
                        "acquisition_index": schedule.acquisition_index,
                        "schedule_digest": schedule.digest,
                        "eligible": eligible,
                        "stability_threshold_met": stable,
                        "speedup": attempt_speedup,
                        "reference_timing": performance.get("timing", {}).get(
                            "reference"
                        ),
                        "candidate_timing": performance.get("timing", {}).get(
                            "candidate"
                        ),
                        "reference_measurements_ms": performance.get(
                            "timing", {}
                        ).get("reference_measurements_ms"),
                        "candidate_measurements_ms": performance.get(
                            "timing", {}
                        ).get("candidate_measurements_ms"),
                    }
                )
                selected_performance = performance
                selected_speedup = attempt_speedup
                selected_eligible = eligible
                if not eligible or stable:
                    break
            if selected_performance is None:
                raise RuntimeError("No performance acquisition was executed")
            selected_performance["window_calibration"] = asdict(performance_calibration)
            selected_performance["acquisition_count"] = len(acquisition_history)
            selected_performance["maximum_acquisitions"] = len(performance_schedules)
            selected_performance["reacquisition_triggered"] = (
                len(acquisition_history) > 1
            )
            selected_performance["acquisition_history"] = acquisition_history
            result["performance"] = selected_performance
            speedup = selected_speedup
            result["passed"] = result["passed"] and selected_eligible
    except CandidateExecutionError as error:
        candidate_prepared = False
        result["passed"] = False
        result["candidate_error"] = _candidate_error_details(error)
    except WorkerProtocolError:
        raise
    except Exception as error:
        if strict_infrastructure_boundary:
            raise
        result["passed"] = False
        result["candidate_error"] = {
            "type": f"{type(error).__module__}.{type(error).__name__}",
            "message": str(error),
            "traceback": traceback.format_exc(),
        }
    finally:
        if candidate_prepared:
            try:
                candidate_worker.release_case(case.case_id)
            except CandidateExecutionError as release_error:
                if (
                    strict_infrastructure_boundary
                    and not _candidate_left_cuda_capture_active(release_error)
                ):
                    raise
                result["passed"] = False
                speedup = None
                result["candidate_error"] = {
                    "type": release_error.error_type,
                    "message": str(release_error),
                    "traceback": release_error.worker_traceback,
                    "phase": "candidate_release",
                }
            except Exception as release_error:
                if strict_infrastructure_boundary:
                    raise
                result["passed"] = False
                speedup = None
                result["candidate_error"] = {
                    "type": f"{type(release_error).__module__}.{type(release_error).__name__}",
                    "message": str(release_error),
                    "traceback": traceback.format_exc(),
                }
    return result, speedup


def evaluate_task_candidate(
    *,
    task_dir: str | Path,
    contract: TaskContract,
    plan: TaskCasePlan,
    protocol: EvaluationProtocol,
    candidate_path: str | Path,
    candidate_entry_point: str = "ModelNew",
    device: torch.device | str = "cuda:0",
    performance_schedule_seed: int | None = None,
    search_performance_case: CaseSpec | None = None,
    trusted_initialization_path: str | Path | None = None,
    trusted_initialization_function: str | None = None,
    worker_diagnostics_root: str | Path | None = None,
    timing_model_type: type | None = None,
) -> dict[str, Any]:
    if (trusted_initialization_path is None) != (
        trusted_initialization_function is None
    ):
        raise ValueError(
            "Trusted initialization path and function must be provided together"
        )
    validate_task_case_plan(plan, contract, protocol)
    if search_performance_case is not None:
        evaluation_set = plan.cases[0].evaluation_set
        if evaluation_set != EvaluationSetName.DEVELOPMENT:
            raise ValueError(
                "A supplemental search-performance case is only valid for development"
            )
        if any(case.purpose == CasePurpose.PERFORMANCE for case in plan.cases):
            raise ValueError(
                "A supplemental search-performance case cannot be mixed with "
                "committed performance cases"
            )
        first_case = plan.cases[0]
        expected = first_case.model_copy(
            update={
                "case_id": search_performance_case.case_id,
                "purpose": CasePurpose.PERFORMANCE,
                "role": search_performance_case.role,
            }
        )
        if search_performance_case != expected:
            raise ValueError(
                "The search-performance case must reuse the first committed "
                "development case exactly"
            )
    resolved_device = torch.device(device)
    if resolved_device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA evaluation requested, but CUDA is unavailable")
        if resolved_device.index is None:
            resolved_device = torch.device("cuda", torch.cuda.current_device())
        torch.cuda.set_device(resolved_device)

    timer = load_native_timer(require_cuda=resolved_device.type == "cuda")
    module_load_seed = plan.cases[0].init_seed
    task_module, generator_module, reference_namespace = _load_reference_modules(
        task_dir,
        contract,
        module_load_seed=module_load_seed,
    )
    with reference_namespace.activated():
        evaluation_set = plan.cases[0].evaluation_set
        case_results: list[dict[str, Any]] = []
        timing_speedups: list[float] = []

        correctness_cases = [
            case for case in plan.cases if case.purpose == CasePurpose.CORRECTNESS
        ]
        performance_cases = [
            case for case in plan.cases if case.purpose == CasePurpose.PERFORMANCE
        ]
        committed_performance_case_count = len(performance_cases)
        if search_performance_case is not None:
            performance_cases.append(search_performance_case)
        performance_schedules: dict[str, tuple[PerformanceSchedule, ...]] = {}
        performance_calibrations: dict[str, _PerformanceCalibration] = {}
        if performance_cases:
            if performance_schedule_seed is None:
                performance_schedule_seed = secrets.randbits(63)
            if performance_schedule_seed < 0 or performance_schedule_seed >= 2**63:
                raise ValueError(
                    "performance_schedule_seed must be a non-negative signed 63-bit integer"
                )
            occupied_input_seeds = {case.input_seed for case in plan.cases}
            for case in performance_cases:
                try:
                    calibration = _calibrate_performance_case(
                        task_module=task_module,
                        generator_module=generator_module,
                        contract=contract,
                        base_case=case,
                        protocol=protocol,
                        device=resolved_device,
                        reference_namespace=reference_namespace,
                        timer=timer,
                        forbidden_input_seeds=occupied_input_seeds,
                        timing_model_type=timing_model_type,
                    )
                finally:
                    _release_case_resources(resolved_device)
                performance_calibrations[case.case_id] = calibration
                occupied_input_seeds.update(calibration.input_seeds)
                profile = protocol.performance.profiles[contract.performance_profile]
                schedules: list[PerformanceSchedule] = []
                for acquisition_index in range(
                    protocol.performance.reacquisition.maximum_acquisitions
                ):
                    schedule = build_performance_schedule(
                        case,
                        profile,
                        guard_runs=protocol.performance.guard_runs_per_case,
                        schedule_seed=performance_schedule_seed,
                        forwards_per_window=calibration.forwards_per_window,
                        acquisition_index=acquisition_index,
                        paired_execution_order=(
                            protocol.performance.paired_execution_order
                        ),
                        forbidden_input_seeds=occupied_input_seeds,
                    )
                    schedules.append(schedule)
                    occupied_input_seeds.update(schedule.input_seeds)
                performance_schedules[case.case_id] = tuple(schedules)
        performance_invocations = {
            invocation.case.case_id: invocation
            for schedules in performance_schedules.values()
            for schedule in schedules
            for invocation in schedule.invocations
        }
        expected_invocation_count = sum(
            len(schedule.invocations)
            for schedules in performance_schedules.values()
            for schedule in schedules
        )
        if len(performance_invocations) != expected_invocation_count:
            raise RuntimeError("Performance invocation IDs are not unique within the task")
        performance_invocation_groups = {
            schedule.group_id: tuple(
                invocation.case.case_id for invocation in schedule.invocations
            )
            for schedules in performance_schedules.values()
            for schedule in schedules
        }
        performance_group_case_ids = {
            schedule.group_id: case_id
            for case_id, schedules in performance_schedules.items()
            for schedule in schedules
        }
        try:
            candidate_worker_context = CandidateWorker(
                diagnostics_root=worker_diagnostics_root,
                candidate_path=candidate_path,
                candidate_entry_point=candidate_entry_point,
                module_load_seed=module_load_seed,
                device=resolved_device,
                synchronization_policy=protocol.parameter_synchronization,
                performance_invocations=performance_invocations,
                performance_invocation_groups=performance_invocation_groups,
                performance_group_case_ids=performance_group_case_ids,
                excluded_import_roots=reference_namespace.roots,
                trusted_initialization_path=trusted_initialization_path,
                trusted_initialization_function=trusted_initialization_function,
            )
        except CandidateExecutionError as error:
            candidate_error = {
                **_candidate_error_details(error),
                "phase": "candidate_startup",
            }
            evaluation_cases = (
                *plan.cases,
                *((search_performance_case,) if search_performance_case else ()),
            )
            case_results.extend(
                {
                    "case_id": case.case_id,
                    "purpose": case.purpose.value,
                    "input_seed": case.input_seed,
                    "init_seed": case.init_seed,
                    "parameters": case.parameters,
                    "coverage": list(case.coverage),
                    "role": case.role,
                    "passed": False,
                    "candidate_error": candidate_error,
                }
                for case in evaluation_cases
            )
        else:
            with candidate_worker_context as candidate_worker:
                for case in correctness_cases:
                    try:
                        result, speedup = _evaluate_case(
                            task_module=task_module,
                            generator_module=generator_module,
                            candidate_worker=candidate_worker,
                            contract=contract,
                            case=case,
                            protocol=protocol,
                            device=resolved_device,
                            reference_namespace=reference_namespace,
                            timer=timer,
                            trusted_initialization_function=(
                                trusted_initialization_function
                            ),
                            strict_infrastructure_boundary=(
                                search_performance_case is not None
                            ),
                        )
                    finally:
                        _release_case_resources(resolved_device)
                    case_results.append(result)
                    if speedup is not None:
                        timing_speedups.append(speedup)

                correctness_passed = all(result["passed"] for result in case_results)
                if correctness_passed:
                    for case in performance_cases:
                        try:
                            result, speedup = _evaluate_case(
                                task_module=task_module,
                                generator_module=generator_module,
                                candidate_worker=candidate_worker,
                                contract=contract,
                                case=case,
                                protocol=protocol,
                                device=resolved_device,
                                reference_namespace=reference_namespace,
                                timer=timer,
                                performance_schedules=performance_schedules[case.case_id],
                                timing_model_type=timing_model_type,
                                performance_calibration=(
                                    performance_calibrations[case.case_id]
                                ),
                                trusted_initialization_function=(
                                    trusted_initialization_function
                                ),
                                strict_infrastructure_boundary=(
                                    search_performance_case is not None
                                ),
                            )
                        finally:
                            _release_case_resources(resolved_device)
                        case_results.append(result)
                        if speedup is not None:
                            timing_speedups.append(speedup)
                else:
                    case_results.extend(
                        {
                            "case_id": case.case_id,
                            "purpose": case.purpose.value,
                            "role": case.role,
                            "passed": False,
                            "skipped": "correctness_gate_failed",
                        }
                        for case in performance_cases
                    )

        _release_case_resources(resolved_device)

        committed_case_results = [
            result
            for result in case_results
            if search_performance_case is None
            or result["case_id"] != search_performance_case.case_id
        ]
        supplemental_result = next(
            (
                result
                for result in case_results
                if search_performance_case is not None
                and result["case_id"] == search_performance_case.case_id
            ),
            None,
        )
        passed_count = sum(bool(case["passed"]) for case in committed_case_results)
        all_evaluations_passed = passed_count == len(committed_case_results) and (
            supplemental_result is None or bool(supplemental_result["passed"])
        )
        report: dict[str, Any] = {
            "schema_version": 3,
            "protocol_id": protocol.protocol_id,
            "task_id": contract.task_id,
            "evaluation_set": evaluation_set.value,
            "device": str(resolved_device),
            "case_count": len(committed_case_results),
            "correctness_case_count": sum(
                case.purpose == CasePurpose.CORRECTNESS for case in plan.cases
            ),
            "performance_case_count": committed_performance_case_count,
            "passed_case_count": passed_count,
            "passed": all_evaluations_passed,
            "parameter_synchronization": protocol.parameter_synchronization.method,
            "module_load_seed_source": protocol.module_loading.seed_source,
            "module_load_seed": module_load_seed,
            "candidate_execution": "spawned_process",
            "worker_to_host_serialization": "validated_json_and_raw_tensor_frames",
            "host_to_worker_transport": "validated_json_and_raw_tensor_frames",
            "cuda_ipc_cleanup": "not_applicable_no_cuda_ipc_tensor_transport",
            "timing_backend": "native_cuda_events"
            if resolved_device.type == "cuda"
            else "native_steady_clock",
            "performance_timing_boundary": (
                "pre_window_device_sync_start_event_sync_fresh_input_forwards_"
                "post_window_device_sync_end_event_normalized_per_forward"
            ),
            "performance_fresh_input_per_forward": True,
            "performance_measurement_window": (
                protocol.performance.measurement_window.model_dump(mode="json")
            ),
            "performance_paired_execution_order": (
                protocol.performance.paired_execution_order
            ),
            "performance_reacquisition": (
                protocol.performance.reacquisition.model_dump(mode="json")
            ),
            "candidate_performance_result_transport": (
                "native_authenticated_case_packet_after_all_invocations"
            ),
            "performance_guard_runs_per_case": (
                protocol.performance.guard_runs_per_case if performance_cases else 0
            ),
            "performance_schedule_seed": performance_schedule_seed,
            "cases": committed_case_results,
        }
        if supplemental_result is not None:
            report.update(
                {
                    "evaluation_mode": "search_feedback",
                    "search_performance_case_count": 1,
                    "search_performance": supplemental_result,
                    "evaluated_case_role_count": len(case_results),
                }
            )
        if timing_speedups:
            report["geometric_mean_speedup"] = (
                math.exp(statistics.fmean(math.log(value) for value in timing_speedups))
                if len(timing_speedups) == len(performance_cases)
                else None
            )
        report["performance_eligible"] = (
            len(timing_speedups) == len(performance_cases)
            if performance_cases
            else None
        )
        return report


def render_feedback(
    report: dict[str, Any], protocol: EvaluationProtocol
) -> dict[str, Any]:
    evaluation_set = EvaluationSetName(report["evaluation_set"])
    feedback = getattr(protocol.evaluation_sets, evaluation_set.value).feedback

    if feedback == "detailed":
        return report
    if feedback == "aggregate_after_completion":
        parity_errors: list[tuple[float, float]] = []
        for case in report["cases"]:
            parity = case.get("parity")
            if parity is None:
                continue
            absolute = max(
                (leaf.get("max_absolute_error") or 0.0 for leaf in parity["leaves"]),
                default=0.0,
            )
            relative = max(
                (leaf.get("max_relative_error") or 0.0 for leaf in parity["leaves"]),
                default=0.0,
            )
            parity_errors.append((absolute, relative))
        return {
            "schema_version": report["schema_version"],
            "protocol_id": report["protocol_id"],
            "task_id": report["task_id"],
            "evaluation_set": report["evaluation_set"],
            "case_count": report["case_count"],
            "correctness_case_count": report["correctness_case_count"],
            "performance_case_count": report["performance_case_count"],
            "passed_case_count": report["passed_case_count"],
            "passed": report["passed"],
            "geometric_mean_speedup": report.get("geometric_mean_speedup"),
            "maximum_absolute_error": max(
                (item[0] for item in parity_errors), default=None
            ),
            "maximum_relative_error": max(
                (item[1] for item in parity_errors), default=None
            ),
        }
    raise ValueError(f"Unsupported feedback policy: {feedback!r}")
