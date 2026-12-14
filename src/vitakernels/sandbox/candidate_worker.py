"""Spawned-process execution for untrusted candidate modules."""

from __future__ import annotations

import gc
import multiprocessing.connection
import os
import secrets
import sys
import tempfile
import traceback
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.multiprocessing as torch_multiprocessing

from vitakernels.evaluation.graph_transport import is_dgl_graph, iter_dgl_graph_tensors, move_dgl_graph
from vitakernels.sandbox.ipc import (
    WorkerProtocolError,
    _select_reconstruction_stride,
    receive_safe_message,
    send_safe_message,
)
from vitakernels.evaluation.native_timer import load_native_timer
from vitakernels.evaluation.performance import PerformanceInvocation, PerformanceInvocationMode
from vitakernels.evaluation.performance_packet import (
    COLLECTION_TOKEN_BYTES,
    MAC_KEY_BYTES,
    MAX_PERFORMANCE_PACKET_BYTES,
    MODE_TOKEN_BYTES,
    decode_performance_packet,
)
from vitakernels.evaluation.runtime import (
    LocalModuleNamespace,
    ReproducibleRngState,
    load_module,
    restore_reproducible_rng_state,
    set_reproducible_seed,
)
from vitakernels.evaluation.schema import ParameterSynchronizationPolicy
from vitakernels.evaluation.state import synchronize_candidate_state


@dataclass(frozen=True)
class _WorkerConfiguration:
    candidate_path: str
    candidate_entry_point: str
    module_load_seed: int
    device: str
    synchronization_policy: ParameterSynchronizationPolicy
    excluded_import_roots: tuple[str, ...]
    trusted_initialization_path: str | None
    trusted_initialization_function: str | None


class CandidateExecutionError(RuntimeError):
    def __init__(self, error_type: str, message: str, worker_traceback: str) -> None:
        super().__init__(message)
        self.error_type = error_type
        self.worker_traceback = worker_traceback


class CandidateWorkerCrashError(CandidateExecutionError):
    """An evidenced candidate failure that terminated its isolated worker."""

    failure_kind: str
    failure_message: str

    def __init__(self, evidence: dict[str, Any]) -> None:
        super().__init__(
            f"{type(self).__module__}.{type(self).__name__}",
            self.failure_message,
            evidence["traceback"],
        )
        self.worker_diagnostics = evidence["worker_diagnostics"]
        self.classification_id = evidence["classification_id"]


class CandidateCompilationError(CandidateWorkerCrashError):
    """A naturally terminated worker with positive native compiler evidence."""

    failure_kind = "candidate_compilation_failed"
    failure_message = "Candidate compilation failed: native compiler terminated while compiling this candidate"


class CandidateRuntimeCrashError(CandidateWorkerCrashError):
    """A naturally terminated worker with a verified direct candidate stack."""

    failure_kind = "candidate_runtime_failed"
    failure_message = "Candidate execution failed: native process crashed while executing this candidate"


@dataclass(frozen=True)
class CandidatePerformanceResult:
    elapsed_ms: float | None
    output_metadata: Any | None
    frozen_output: Any | None


@dataclass(frozen=True)
class _PerformanceResultGroup:
    case_id: str
    collection_token: bytes
    mac_key: bytes
    invocation_ids_by_token: dict[bytes, str]
    modes_by_token: dict[bytes, PerformanceInvocationMode]


def _validate_inputs(inputs: Any, device: torch.device) -> tuple[Any, ...]:
    if not isinstance(inputs, tuple):
        raise TypeError("Candidate worker inputs must be a tuple")
    tensor_count = 0

    def visit(value: Any, path: str) -> None:
        nonlocal tensor_count
        if torch.is_tensor(value):
            tensor_count += 1
            if value.device != device:
                raise ValueError(
                    f"Candidate worker tensor {path} is on {value.device}, expected {device}"
                )
            return
        if is_dgl_graph(value):
            if value.device != device:
                raise ValueError(
                    f"Candidate worker graph {path} is on {value.device}, expected {device}"
                )
            for tensor_path, tensor in iter_dgl_graph_tensors(value, path):
                visit(tensor, tensor_path)
            return
        if isinstance(value, (str, bytes, int, float, bool, torch.dtype, type(None))):
            return
        if isinstance(value, dict):
            for key, item in value.items():
                visit(item, f"{path}[{key!r}]")
            return
        if isinstance(value, (list, tuple)):
            for index, item in enumerate(value):
                visit(item, f"{path}[{index}]")
            return
        raise TypeError(
            f"Unsupported candidate worker input at {path}: {type(value).__name__}"
        )

    visit(inputs, "$")
    if tensor_count == 0:
        raise ValueError("Candidate worker received no tensor inputs")
    return inputs


def _copy_inputs_to_device(
    inputs: tuple[Any, ...],
    device: torch.device,
    tensor_to: Any,
    tensor_stride: Any,
    empty_strided: Any,
    tensor_copy: Any,
    select_reconstruction_stride: Any = _select_reconstruction_stride,
) -> tuple[Any, ...]:
    object_memo: dict[int, Any] = {}

    def copy_value(value: Any) -> Any:
        if torch.is_tensor(value):
            object_id = id(value)
            if object_id not in object_memo:
                copied = tensor_to(
                    value,
                    device=device,
                    non_blocking=False,
                    copy=True,
                )
                reconstruction_stride = select_reconstruction_stride(
                    value.dtype,
                    list(value.shape),
                    list(tensor_stride(value)),
                )
                if list(tensor_stride(copied)) != reconstruction_stride:
                    staged = empty_strided(
                        value.shape,
                        reconstruction_stride,
                        dtype=value.dtype,
                        device=device,
                    )
                    tensor_copy(staged, copied)
                    copied = staged
                object_memo[object_id] = copied
            return object_memo[object_id]
        if is_dgl_graph(value):
            object_id = id(value)
            if object_id not in object_memo:
                object_memo[object_id] = move_dgl_graph(value, device)
            return object_memo[object_id]
        if isinstance(value, tuple):
            return tuple(copy_value(item) for item in value)
        if isinstance(value, list):
            return [copy_value(item) for item in value]
        if isinstance(value, dict):
            return {key: copy_value(item) for key, item in value.items()}
        if isinstance(value, (str, bytes, int, float, bool, torch.dtype, type(None))):
            return value
        raise TypeError(
            f"Unsupported staged candidate input type: {type(value).__name__}"
        )

    copied = copy_value(inputs)
    if not isinstance(copied, tuple):
        raise RuntimeError("Staged candidate inputs changed positional structure")
    return copied


def _encode_rng_state(state: ReproducibleRngState) -> dict[str, Any]:
    numpy_state = state.numpy_state
    if len(numpy_state) != 5 or not isinstance(numpy_state[1], np.ndarray):
        raise TypeError("NumPy RNG state has an unsupported structure")
    return {
        "python_state": state.python_state,
        "numpy_bit_generator": numpy_state[0],
        "numpy_keys": torch.from_numpy(numpy_state[1].copy()).to(torch.int64),
        "numpy_position": numpy_state[2],
        "numpy_has_gauss": numpy_state[3],
        "numpy_cached_gaussian": numpy_state[4],
        "torch_cpu_state": state.torch_cpu_state,
        "torch_cuda_state": state.torch_cuda_state,
        "cuda_device_index": state.cuda_device_index,
    }


def _decode_rng_state(payload: Any) -> ReproducibleRngState:
    expected_keys = {
        "python_state",
        "numpy_bit_generator",
        "numpy_keys",
        "numpy_position",
        "numpy_has_gauss",
        "numpy_cached_gaussian",
        "torch_cpu_state",
        "torch_cuda_state",
        "cuda_device_index",
    }
    if not isinstance(payload, dict) or set(payload) != expected_keys:
        raise WorkerProtocolError("Malformed constructor RNG state")
    numpy_keys = payload["numpy_keys"]
    if (
        not torch.is_tensor(numpy_keys)
        or numpy_keys.device.type != "cpu"
        or numpy_keys.dtype != torch.int64
        or numpy_keys.ndim != 1
    ):
        raise WorkerProtocolError("Malformed NumPy RNG key tensor")
    torch_cpu_state = payload["torch_cpu_state"]
    torch_cuda_state = payload["torch_cuda_state"]
    if (
        not torch.is_tensor(torch_cpu_state)
        or torch_cpu_state.device.type != "cpu"
        or torch_cpu_state.dtype != torch.uint8
        or torch_cpu_state.ndim != 1
    ):
        raise WorkerProtocolError("Malformed PyTorch CPU RNG state")
    if torch_cuda_state is not None and (
        not torch.is_tensor(torch_cuda_state)
        or torch_cuda_state.device.type != "cpu"
        or torch_cuda_state.dtype != torch.uint8
        or torch_cuda_state.ndim != 1
    ):
        raise WorkerProtocolError("Malformed PyTorch CUDA RNG state")
    numpy_state = (
        payload["numpy_bit_generator"],
        numpy_keys.numpy().astype(np.uint32, copy=True),
        payload["numpy_position"],
        payload["numpy_has_gauss"],
        payload["numpy_cached_gaussian"],
    )
    return ReproducibleRngState(
        python_state=payload["python_state"],
        numpy_state=numpy_state,
        torch_cpu_state=torch_cpu_state,
        torch_cuda_state=torch_cuda_state,
        cuda_device_index=payload["cuda_device_index"],
    )


def _send_error(
    send_bytes: Any,
    *,
    kind: str,
    error: BaseException,
    sender: Any = send_safe_message,
    traceback_text: str | None = None,
) -> None:
    sender(
        send_bytes,
        metadata={
            "kind": kind,
            "error_type": f"{type(error).__module__}.{type(error).__name__}",
            "message": str(error),
            "traceback": traceback_text or traceback.format_exc(),
        },
    )


def _collect_worker_resources(empty_cache: Any) -> None:
    gc.collect()
    empty_cache()


def _worker_main(
    connection: multiprocessing.connection.Connection,
    configuration: _WorkerConfiguration,
) -> None:
    receive_bytes = connection.recv_bytes
    send_bytes = connection.send_bytes
    candidate_path = configuration.candidate_path
    candidate_entry_point = configuration.candidate_entry_point
    module_load_seed = configuration.module_load_seed
    device = torch.device(configuration.device)
    synchronization_policy = configuration.synchronization_policy
    excluded_import_roots = configuration.excluded_import_roots
    trusted_initialization_path = configuration.trusted_initialization_path
    trusted_initialization_function = configuration.trusted_initialization_function
    configuration = None
    active_model: torch.nn.Module | None = None
    active_case_id: str | None = None
    extension_directory = tempfile.TemporaryDirectory(
        prefix="vitakernels-candidate-extensions-",
        ignore_cleanup_errors=True,
    )
    extension_cleanup = extension_directory.cleanup

    try:
        # Candidate code does not need campaign control variables, and exposing
        # their paths would let it inspect or mutate host-side search state.
        for name in tuple(os.environ):
            if name.startswith("VITAKERNELS_"):
                os.environ.pop(name, None)
        python_bin = str(Path(sys.executable).resolve().parent)
        path_entries = os.environ.get("PATH", "").split(os.pathsep)
        if python_bin not in path_entries:
            os.environ["PATH"] = os.pathsep.join((python_bin, *path_entries))
        os.environ["TORCH_EXTENSIONS_DIR"] = extension_directory.name
        excluded_roots = {Path(root).resolve() for root in excluded_import_roots}
        filtered_path: list[str] = []
        for item in sys.path:
            try:
                resolved_item = Path(item or ".").resolve()
            except (OSError, RuntimeError):
                filtered_path.append(item)
                continue
            if resolved_item not in excluded_roots:
                filtered_path.append(item)
        sys.path[:] = filtered_path

        if device.type == "cuda":
            if device.index is None:
                raise ValueError("Candidate worker requires an explicit CUDA index")
            torch.cuda.set_device(device)
        timer = load_native_timer(require_cuda=device.type == "cuda")
        # Capture trusted callables before executing candidate module top-level code.
        inference_mode = torch.inference_mode
        module_eval = torch.nn.Module.eval
        module_to = torch.nn.Module.to
        empty_cache = torch.cuda.empty_cache if device.type == "cuda" else lambda: None
        restore_rng = restore_reproducible_rng_state
        seed_reproducibly = set_reproducible_seed
        decode_rng = _decode_rng_state
        native_snapshot_output = timer._snapshot_output
        native_execute_token_deferred = timer._execute_token_deferred
        native_register_performance_plan = timer._register_performance_plan
        native_collect_performance_results = timer._collect_performance_results
        native_device_index = device.index if device.type == "cuda" else -1
        staging_device = torch.device("cpu")
        # Prepare output frames before publishing their header. If a candidate
        # returns a stale CUDA Graph tensor, its serialization error can then be
        # reported as a case_error without corrupting the message stream.
        safe_send = partial(
            send_safe_message,
            prepare_tensor_frames_before_header=True,
        )
        safe_receive = receive_safe_message
        safe_send_error = _send_error
        sync_state = synchronize_candidate_state
        validate_inputs = _validate_inputs
        copy_inputs_to_device = _copy_inputs_to_device
        tensor_to = torch.Tensor.to
        tensor_stride = torch.Tensor.stride
        empty_strided = torch.empty_strided
        tensor_copy = torch.Tensor.copy_
        select_reconstruction_stride = _select_reconstruction_stride

        safe_send(send_bytes, metadata={"kind": "performance_registration_ready"})
        registration_metadata, registration_values = safe_receive(receive_bytes)
        if registration_metadata != {"kind": "register_performance_plan"} or set(
            registration_values
        ) != {"group_entries", "mode_entries"}:
            raise WorkerProtocolError("Malformed performance-plan registration")
        mode_entries = registration_values["mode_entries"]
        group_entries = registration_values["group_entries"]
        if not isinstance(mode_entries, list) or not isinstance(group_entries, list):
            raise WorkerProtocolError("Performance-plan entries must be lists")
        native_register_performance_plan(mode_entries, group_entries)
        registration_metadata = None
        registration_values = None
        mode_entries = None
        group_entries = None
        safe_send(send_bytes, metadata={"kind": "performance_plan_registered"})

        candidate_init_provider = None
        if trusted_initialization_path is not None:
            candidate_import_path = list(sys.path)
            seed_reproducibly(module_load_seed)
            initialization_module = load_module(
                trusted_initialization_path,
                role="isolated_reference_initialization",
            )
            candidate_init_provider = getattr(
                initialization_module,
                trusted_initialization_function,
                None,
            )
            if not callable(candidate_init_provider):
                raise TypeError(
                    "Trusted initialization function "
                    f"{trusted_initialization_function!r} is not callable"
                )
            initialization_path = Path(trusted_initialization_path).resolve()
            initialization_roots = [initialization_path.parent]
            initialization_bundle = initialization_path.parent / "bundle"
            if initialization_bundle.is_dir():
                initialization_roots.append(initialization_bundle)
            initialization_namespace = LocalModuleNamespace.capture_current(
                *initialization_roots
            )
            # Keep the trusted provider object, but do not expose reference-local
            # modules or import roots while executing candidate top-level code.
            initialization_namespace.deactivate()
            sys.path[:] = candidate_import_path

        seed_reproducibly(module_load_seed)
        candidate_module = load_module(
            candidate_path,
            role="isolated_candidate",
        )
        candidate_class = getattr(
            candidate_module,
            candidate_entry_point,
            None,
        )
        if not isinstance(candidate_class, type) or not issubclass(
            candidate_class, torch.nn.Module
        ):
            raise TypeError(
                f"Candidate entry point {candidate_entry_point!r} "
                "must be a torch.nn.Module class"
            )
        safe_send(send_bytes, metadata={"kind": "ready"})
    except BaseException as error:
        try:
            _send_error(send_bytes, kind="startup_error", error=error)
        finally:
            connection.close()
            extension_cleanup()
        return

    while True:
        model: torch.nn.Module | None = None
        try:
            metadata, values = safe_receive(receive_bytes)
        except WorkerProtocolError:
            break
        try:
            command = metadata.get("kind")
            if command == "shutdown_request":
                if metadata != {"kind": "shutdown_request"} or values:
                    raise WorkerProtocolError("Malformed shutdown request")
                if active_model is not None:
                    active_model = None
                    _collect_worker_resources(empty_cache)
                safe_send(send_bytes, metadata={"kind": "shutdown"})
                break

            if command == "run_case_request":
                if set(metadata) != {"kind", "case_id", "init_seed"} or set(
                    values
                ) != {
                    "constructor_rng_state",
                    "first_inputs",
                    "init_arguments",
                    "reference_state",
                    "second_inputs",
                }:
                    raise WorkerProtocolError("Malformed run-case request")
                if active_model is not None or active_case_id is not None:
                    raise RuntimeError("Previous candidate case was not released")
                case_id = metadata["case_id"]
                if not isinstance(case_id, str) or not case_id:
                    raise WorkerProtocolError("Run-case request has an invalid case ID")
                init_seed = metadata["init_seed"]
                if not isinstance(init_seed, int) or isinstance(init_seed, bool):
                    raise WorkerProtocolError("Run-case request has an invalid init seed")
                if candidate_init_provider is not None:
                    seed_reproducibly(init_seed)
                    init_arguments = candidate_init_provider()
                else:
                    init_arguments = values["init_arguments"]
                if not isinstance(init_arguments, (list, tuple)):
                    raise WorkerProtocolError(
                        "Candidate constructor arguments must be a list or tuple"
                    )
                restore_rng(decode_rng(values["constructor_rng_state"]))
                model = candidate_class(*tuple(init_arguments))
                if not isinstance(model, torch.nn.Module):
                    raise TypeError(
                        "Candidate constructor did not return torch.nn.Module"
                    )
                module_eval(model)
                model = module_to(model, device=device)
                sync_state(
                    values["reference_state"],
                    model,
                    synchronization_policy,
                )
                staged_first_inputs = validate_inputs(
                    values["first_inputs"],
                    staging_device,
                )
                staged_second_inputs = validate_inputs(
                    values["second_inputs"],
                    staging_device,
                )
                first_inputs = copy_inputs_to_device(
                    staged_first_inputs,
                    device,
                    tensor_to,
                    tensor_stride,
                    empty_strided,
                    tensor_copy,
                    select_reconstruction_stride,
                )
                second_inputs = copy_inputs_to_device(
                    staged_second_inputs,
                    device,
                    tensor_to,
                    tensor_stride,
                    empty_strided,
                    tensor_copy,
                    select_reconstruction_stride,
                )
                validate_inputs(first_inputs, device)
                validate_inputs(second_inputs, device)
                values = None
                metadata = None
                staged_first_inputs = None
                staged_second_inputs = None
                # Freeze each result before a later call can overwrite shared
                # tensors, views, containers, or CUDA Graph output storage.
                with inference_mode():
                    first_output = model(*first_inputs)
                first_output = native_snapshot_output(first_output, native_device_index)
                with inference_mode():
                    second_output = model(*second_inputs)
                second_output = native_snapshot_output(second_output, native_device_index)
                active_model = model
                active_case_id = case_id
                safe_send(
                    send_bytes,
                    metadata={"kind": "case_result", "case_id": case_id},
                    values={
                        "first_output": first_output,
                        "second_output": second_output,
                    },
                )
                first_inputs = None
                second_inputs = None
                first_output = None
                second_output = None
                continue

            if command == "performance_invocation_request":
                if set(metadata) != {"kind", "case_id", "invocation_id"} or set(
                    values
                ) != {"input_batches", "mode_token"}:
                    raise WorkerProtocolError("Malformed performance request")
                case_id = metadata["case_id"]
                invocation_id = metadata["invocation_id"]
                if (
                    not isinstance(case_id, str)
                    or not isinstance(invocation_id, str)
                    or not case_id
                    or not invocation_id
                ):
                    raise WorkerProtocolError(
                        "Performance request has an invalid identity"
                    )
                if active_model is None or active_case_id != case_id:
                    raise RuntimeError(
                        "Performance request does not match the active case"
                    )
                raw_batches = values["input_batches"]
                if not isinstance(raw_batches, tuple) or not raw_batches:
                    raise WorkerProtocolError(
                        "Performance requests require non-empty input batches"
                    )
                staged_batches = tuple(
                    validate_inputs(inputs, staging_device) for inputs in raw_batches
                )
                input_batches = tuple(
                    copy_inputs_to_device(
                        staged_inputs,
                        device,
                        tensor_to,
                        tensor_stride,
                        empty_strided,
                        tensor_copy,
                        select_reconstruction_stride,
                    )
                    for staged_inputs in staged_batches
                )
                for inputs in input_batches:
                    validate_inputs(inputs, device)
                native_execute_token_deferred(
                    active_model,
                    input_batches,
                    values["mode_token"],
                    native_device_index,
                )

                # Performance inputs are CPU-staged, then copied to the target
                # device outside the native timing boundary. Drop both copies
                # before acknowledging this invocation.
                input_batches = None
                staged_batches = None
                raw_batches = None
                values = None
                metadata = None
                safe_send(
                    send_bytes,
                    metadata={
                        "kind": "performance_invocation_complete",
                        "case_id": case_id,
                        "invocation_id": invocation_id,
                    },
                )
                continue

            if command == "collect_performance_results_request":
                if set(metadata) != {"kind", "case_id"} or set(values) != {
                    "collection_token"
                }:
                    raise WorkerProtocolError(
                        "Malformed performance-result collection request"
                    )
                case_id = metadata["case_id"]
                collection_token = values["collection_token"]
                if not isinstance(case_id, str) or not case_id:
                    raise WorkerProtocolError(
                        "Performance-result collection has an invalid case ID"
                    )
                if active_model is None or active_case_id != case_id:
                    raise RuntimeError(
                        "Performance-result collection does not match the active case"
                    )
                if not isinstance(collection_token, bytes):
                    raise WorkerProtocolError(
                        "Performance collection token must be bytes"
                    )
                sealed_packet = native_collect_performance_results(collection_token)
                collection_token = None
                values = None
                metadata = None
                if not isinstance(sealed_packet, bytes):
                    raise RuntimeError(
                        "Native performance-result collection returned a non-byte packet"
                    )
                send_bytes(sealed_packet)
                sealed_packet = None
                continue

            if command == "release_case_request":
                if set(metadata) != {"kind", "case_id"} or values:
                    raise WorkerProtocolError("Malformed release-case request")
                case_id = metadata["case_id"]
                if not isinstance(case_id, str) or not case_id:
                    raise WorkerProtocolError(
                        "Release-case request has an invalid case ID"
                    )
                if active_model is None or active_case_id != case_id:
                    raise RuntimeError("Release request does not match the active case")
                active_model = None
                active_case_id = None
                model = None
                _collect_worker_resources(empty_cache)
                safe_send(
                    send_bytes,
                    metadata={"kind": "released", "case_id": case_id},
                )
                continue

            raise WorkerProtocolError(
                f"Unsupported candidate worker request kind: {command!r}"
            )
        except BaseException as error:
            error_traceback = traceback.format_exc()
            if active_model is not None:
                active_model = None
                active_case_id = None
            model = None
            try:
                _collect_worker_resources(empty_cache)
            except BaseException as cleanup_error:
                error_traceback += (
                    "\n\nCandidate worker resource cleanup also failed:\n"
                    f"{type(cleanup_error).__module__}."
                    f"{type(cleanup_error).__name__}: {cleanup_error}\n"
                    f"{traceback.format_exc()}"
                )
            safe_send_error(
                send_bytes,
                kind="case_error",
                error=error,
                sender=safe_send,
                traceback_text=error_traceback,
            )

    connection.close()
    extension_cleanup()


class CandidateWorker:
    """Trusted host handle for one isolated candidate interpreter."""

    def __init__(
        self,
        *,
        candidate_path: str | Path,
        candidate_entry_point: str,
        module_load_seed: int,
        device: torch.device,
        synchronization_policy: ParameterSynchronizationPolicy,
        performance_invocations: dict[str, PerformanceInvocation],
        performance_invocation_groups: dict[str, tuple[str, ...]],
        performance_group_case_ids: dict[str, str],
        excluded_import_roots: tuple[str | Path, ...] = (),
        trusted_initialization_path: str | Path | None = None,
        trusted_initialization_function: str | None = None,
        diagnostics_root: str | Path | None = None,
    ) -> None:
        if (trusted_initialization_path is None) != (
            trusted_initialization_function is None
        ):
            raise ValueError(
                "Trusted initialization path and function must be provided together"
            )
        performance_tokens: dict[str, bytes] = {}
        registered_tokens: list[tuple[bytes, str, int, int]] = []
        observed_tokens: set[bytes] = set()

        grouped_invocations = [
            invocation_id
            for invocation_ids in performance_invocation_groups.values()
            for invocation_id in invocation_ids
        ]
        if len(grouped_invocations) != len(set(grouped_invocations)):
            raise ValueError(
                "Performance invocation IDs must belong to exactly one result group"
            )
        if set(grouped_invocations) != set(performance_invocations):
            raise ValueError(
                "Performance result groups must cover every registered invocation"
            )
        if set(performance_invocation_groups) != set(performance_group_case_ids):
            raise ValueError(
                "Every performance result group requires an owning case ID"
            )

        for invocation_id, invocation in performance_invocations.items():
            if not invocation_id:
                raise ValueError("Performance invocation IDs cannot be empty")
            mode = invocation.mode
            if not isinstance(mode, PerformanceInvocationMode):
                raise TypeError("Performance invocation modes must be enum values")
            token = secrets.token_bytes(MODE_TOKEN_BYTES)
            while token in observed_tokens:
                token = secrets.token_bytes(MODE_TOKEN_BYTES)
            observed_tokens.add(token)
            performance_tokens[invocation_id] = token
            registered_tokens.append(
                (
                    token,
                    mode.value,
                    invocation.forward_count,
                    -1
                    if invocation.guard_case_index is None
                    else invocation.guard_case_index,
                )
            )

        result_groups: dict[str, _PerformanceResultGroup] = {}
        registered_groups: list[tuple[bytes, bytes, list[bytes]]] = []
        observed_collection_tokens: set[bytes] = set()
        for group_id, invocation_ids in performance_invocation_groups.items():
            case_id = performance_group_case_ids[group_id]
            if not group_id or not case_id or not invocation_ids:
                raise ValueError(
                    "Performance result groups require a case and invocations"
                )
            collection_token = secrets.token_bytes(COLLECTION_TOKEN_BYTES)
            while collection_token in observed_collection_tokens:
                collection_token = secrets.token_bytes(COLLECTION_TOKEN_BYTES)
            observed_collection_tokens.add(collection_token)
            mac_key = secrets.token_bytes(MAC_KEY_BYTES)
            invocation_tokens = [performance_tokens[item] for item in invocation_ids]
            modes_by_token = {
                performance_tokens[item]: performance_invocations[item].mode
                for item in invocation_ids
            }
            result_groups[group_id] = _PerformanceResultGroup(
                case_id=case_id,
                collection_token=collection_token,
                mac_key=mac_key,
                invocation_ids_by_token={
                    performance_tokens[item]: item for item in invocation_ids
                },
                modes_by_token=modes_by_token,
            )
            registered_groups.append((collection_token, mac_key, invocation_tokens))
        configuration = _WorkerConfiguration(
            candidate_path=str(Path(candidate_path).resolve()),
            candidate_entry_point=candidate_entry_point,
            module_load_seed=module_load_seed,
            device=str(device),
            synchronization_policy=synchronization_policy,
            excluded_import_roots=tuple(
                str(Path(root).resolve()) for root in excluded_import_roots
            ),
            trusted_initialization_path=(
                None
                if trusted_initialization_path is None
                else str(Path(trusted_initialization_path).resolve())
            ),
            trusted_initialization_function=trusted_initialization_function,
        )
        if (sys.platform == "linux" and device.type == "cuda") or os.environ.get(
            "VITAKERNELS_REQUIRE_WORKER_SANDBOX"
        ) == "1":
            from vitakernels.sandbox.worker_sandbox import launch_worker

            parent_connection, process = launch_worker(
                configuration, diagnostics_root=diagnostics_root
            )
        else:
            context = torch_multiprocessing.get_context("spawn")
            parent_connection, child_connection = context.Pipe(duplex=True)
            process = context.Process(
                target=_worker_main,
                args=(child_connection, configuration),
                name="vitakernels-candidate-worker",
                daemon=False,
            )
            process.start()
            child_connection.close()
        self._connection = parent_connection
        self._process = process
        self._candidate_path = Path(configuration.candidate_path)
        self._terminal_error: CandidateWorkerCrashError | None = None
        self._performance_invocations = dict(performance_invocations)
        self._performance_tokens = performance_tokens
        self._performance_result_groups = result_groups
        try:
            metadata, values = self._receive()
            if values:
                raise WorkerProtocolError(
                    "Registration-ready response contained values"
                )
            self._require_kind(metadata, "performance_registration_ready")
            send_safe_message(
                self._connection.send_bytes,
                metadata={"kind": "register_performance_plan"},
                values={
                    "mode_entries": registered_tokens,
                    "group_entries": registered_groups,
                },
            )
            metadata, values = self._receive()
            if values:
                raise WorkerProtocolError("Registration response contained values")
            self._require_kind(metadata, "performance_plan_registered")
            metadata, values = self._receive(candidate_phase="candidate_startup")
            if values:
                raise WorkerProtocolError("Candidate startup response contained values")
            self._require_kind(metadata, "ready")
        except BaseException:
            self.close(force=True)
            raise

    @property
    def process_id(self) -> int:
        if self._process.pid is None:
            raise RuntimeError("Candidate worker has no process ID")
        return self._process.pid

    @property
    def terminal_error(self) -> CandidateWorkerCrashError | None:
        return self._terminal_error

    def _receive(
        self, *, candidate_phase: str | None = None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        worker_exited = False
        try:
            while not self._connection.poll(0.1):
                if not self._process.is_alive():
                    worker_exited = True
                    raise WorkerProtocolError(
                        f"Candidate worker exited with code {self._process.exitcode}"
                    )
            metadata, values = receive_safe_message(self._connection.recv_bytes)
        except Exception as error:
            self._record_worker_failure(error, phase="receive_response")
            if candidate_phase in {
                "candidate_startup", "candidate_forward", "candidate_performance"
            } and (
                worker_exited or isinstance(error.__cause__, (EOFError, ConnectionResetError))
            ):
                inspect_failure = getattr(self._process, "candidate_failure_evidence", None)
                if inspect_failure is not None:
                    try:
                        evidence = inspect_failure(self._candidate_path, phase=candidate_phase)
                    except Exception as diagnostic_error:
                        error.worker_diagnostics_error = str(diagnostic_error)
                    else:
                        if evidence is not None:
                            error_class = (
                                CandidateRuntimeCrashError
                                if evidence.get("failure_kind") == "candidate_runtime_failed"
                                else CandidateCompilationError
                            )
                            terminal_error = error_class(evidence)
                            self._terminal_error = terminal_error
                            raise terminal_error from error
            raise
        if metadata.get("kind") in {"startup_error", "case_error"}:
            required = {"kind", "error_type", "message", "traceback"}
            if set(metadata) != required or not all(
                isinstance(metadata[key], str) for key in required
            ):
                raise WorkerProtocolError("Malformed candidate worker error response")
            raise CandidateExecutionError(
                metadata["error_type"],
                metadata["message"],
                metadata["traceback"],
            )
        return metadata, values

    def _record_worker_failure(self, error: BaseException, *, phase: str) -> None:
        record = getattr(self._process, "record_failure", None)
        if record is not None:
            try:
                error.worker_diagnostics = record(error, phase=phase)
            except Exception as diagnostic_error:
                # Evidence collection must not replace the original evaluator error.
                error.worker_diagnostics_error = str(diagnostic_error)

    @staticmethod
    def _require_kind(metadata: dict[str, Any], expected: str) -> None:
        if metadata.get("kind") != expected:
            raise WorkerProtocolError(
                f"Expected worker response {expected!r}, got {metadata.get('kind')!r}"
            )

    def run_case(
        self,
        *,
        case_id: str,
        init_seed: int,
        init_arguments: tuple[Any, ...],
        constructor_rng_state: ReproducibleRngState,
        reference_state: dict[str, Any],
        first_inputs: tuple[Any, ...],
        second_inputs: tuple[Any, ...],
    ) -> tuple[Any, Any]:
        send_safe_message(
            self._connection.send_bytes,
            metadata={
                "kind": "run_case_request",
                "case_id": case_id,
                "init_seed": init_seed,
            },
            values={
                "init_arguments": init_arguments,
                "constructor_rng_state": _encode_rng_state(constructor_rng_state),
                "reference_state": reference_state,
                "first_inputs": first_inputs,
                "second_inputs": second_inputs,
            },
        )
        metadata, values = self._receive(candidate_phase="candidate_forward")
        self._require_kind(metadata, "case_result")
        if metadata.get("case_id") != case_id or set(values) != {
            "first_output",
            "second_output",
        }:
            raise WorkerProtocolError("Candidate case response identity mismatch")
        return values["first_output"], values["second_output"]

    def run_performance_invocation(
        self,
        *,
        case_id: str,
        invocation_id: str,
        mode: PerformanceInvocationMode,
        input_batches: tuple[tuple[Any, ...], ...],
    ) -> None:
        invocation = self._performance_invocations.get(invocation_id)
        if invocation is None or invocation.mode != mode:
            raise WorkerProtocolError(
                "Performance invocation mode does not match the registered schedule"
            )
        if len(input_batches) != invocation.forward_count:
            raise WorkerProtocolError(
                "Performance input count does not match the registered timing window"
            )
        try:
            mode_token = self._performance_tokens.pop(invocation_id)
        except KeyError as error:
            raise WorkerProtocolError(
                "Performance invocation is unknown or has already executed"
            ) from error
        send_safe_message(
            self._connection.send_bytes,
            metadata={
                "kind": "performance_invocation_request",
                "case_id": case_id,
                "invocation_id": invocation_id,
            },
            values={"mode_token": mode_token, "input_batches": input_batches},
        )
        metadata, values = self._receive(candidate_phase="candidate_performance")
        self._require_kind(metadata, "performance_invocation_complete")
        expected_identity = {
            "case_id": case_id,
            "invocation_id": invocation_id,
        }
        if any(metadata.get(key) != value for key, value in expected_identity.items()):
            raise WorkerProtocolError(
                "Candidate performance response identity mismatch"
            )
        if values or set(metadata) != {
            "kind",
            "case_id",
            "invocation_id",
        }:
            raise WorkerProtocolError("Malformed performance completion response")

    def collect_performance_results(
        self,
        *,
        case_id: str,
        group_id: str,
    ) -> dict[str, CandidatePerformanceResult]:
        try:
            group = self._performance_result_groups.pop(group_id)
        except KeyError as error:
            raise WorkerProtocolError(
                "Performance result group is unknown or already collected"
            ) from error
        if group.case_id != case_id:
            raise WorkerProtocolError(
                "Performance result group does not belong to the active case"
            )
        send_safe_message(
            self._connection.send_bytes,
            metadata={
                "kind": "collect_performance_results_request",
                "case_id": case_id,
            },
            values={"collection_token": group.collection_token},
        )
        while not self._connection.poll(0.1):
            if not self._process.is_alive():
                raise RuntimeError(
                    f"Candidate worker exited with code {self._process.exitcode}"
                )
        packet = self._connection.recv_bytes(MAX_PERFORMANCE_PACKET_BYTES)
        if not isinstance(packet, bytes):
            raise WorkerProtocolError("Candidate performance packet is malformed")
        attested = decode_performance_packet(
            packet,
            mac_key=group.mac_key,
            expected_modes=group.modes_by_token,
        )
        return {
            group.invocation_ids_by_token[token]: CandidatePerformanceResult(
                elapsed_ms=result.elapsed_ms,
                output_metadata=result.output_metadata,
                frozen_output=result.frozen_output,
            )
            for token, result in attested.items()
        }

    def release_case(self, case_id: str) -> None:
        send_safe_message(
            self._connection.send_bytes,
            metadata={"kind": "release_case_request", "case_id": case_id},
        )
        metadata, values = self._receive()
        self._require_kind(metadata, "released")
        if values or metadata.get("case_id") != case_id:
            raise WorkerProtocolError("Candidate release response identity mismatch")

    def close(self, *, force: bool = False) -> None:
        if getattr(self, "_connection", None) is None:
            return
        force = force or getattr(self, "_terminal_error", None) is not None
        try:
            if self._process.is_alive() and not force:
                send_safe_message(
                    self._connection.send_bytes,
                    metadata={"kind": "shutdown_request"},
                )
                metadata, values = self._receive()
                self._require_kind(metadata, "shutdown")
                if values:
                    raise WorkerProtocolError("Shutdown response contained values")
        finally:
            self._connection.close()
            self._connection = None
            self._process.join(timeout=5.0)
            if self._process.is_alive():
                self._process.terminate()
                self._process.join(timeout=5.0)

    def __enter__(self) -> "CandidateWorker":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback_value: Any) -> None:
        if exc is not None:
            self._record_worker_failure(exc, phase="evaluation")
        self.close(force=exc is not None)
