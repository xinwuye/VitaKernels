from __future__ import annotations

import io

import pytest
import torch

from vitakernels.sandbox.candidate_worker import _copy_inputs_to_device
from vitakernels.evaluation.evaluator import (
    _stage_inputs_for_worker,
    _stage_state_for_worker,
)
from vitakernels.evaluation.native_timer import load_native_timer
from vitakernels.sandbox.ipc import (
    WorkerProtocolError,
    _select_reconstruction_stride,
)
from vitakernels.evaluation.performance import (
    PerformanceInvocationMode,
    build_performance_schedule,
)
from vitakernels.evaluation.performance_packet import decode_performance_packet
from vitakernels.evaluation.schema import (
    CasePurpose,
    CaseSpec,
    EvaluationSetName,
    PerformanceProfile,
)


def _case() -> CaseSpec:
    return CaseSpec(
        case_id="final-evaluation-performance-nominal",
        evaluation_set=EvaluationSetName.FINAL_EVALUATION,
        purpose=CasePurpose.PERFORMANCE,
        input_seed=1234,
        init_seed=5678,
        parameters={"length": 8},
        coverage=("length:nominal",),
        role="nominal",
    )


def test_performance_schedule_is_replayable_fresh_and_interleaved() -> None:
    profile = PerformanceProfile(warmup_runs=2, measurement_runs=5)
    first = build_performance_schedule(
        _case(),
        profile,
        guard_runs=3,
        schedule_seed=991,
        forbidden_input_seeds={1234, 4321},
    )
    second = build_performance_schedule(
        _case(),
        profile,
        guard_runs=3,
        schedule_seed=991,
        forbidden_input_seeds={1234, 4321},
    )
    assert first == second
    assert len(first.input_seeds) == len(set(first.input_seeds)) == 10
    assert not set(first.input_seeds) & {1234, 4321}
    assert [item.mode for item in first.invocations[:2]] == [
        PerformanceInvocationMode.WARMUP,
        PerformanceInvocationMode.WARMUP,
    ]
    measured_modes = [item.mode for item in first.invocations[2:]]
    assert measured_modes.count(PerformanceInvocationMode.SCORED) == 5
    assert measured_modes.count(PerformanceInvocationMode.GUARD) == 3
    alternate = build_performance_schedule(
        _case(),
        profile,
        guard_runs=3,
        schedule_seed=992,
        forbidden_input_seeds={1234, 4321},
    )
    assert first.digest != alternate.digest
    assert first.input_seeds == alternate.input_seeds
    assert all(
        "scored" not in invocation.case.case_id
        and "guard" not in invocation.case.case_id
        for invocation in first.invocations[2:]
    )


def test_adaptive_windows_are_fresh_balanced_and_guard_indexed() -> None:
    profile = PerformanceProfile(warmup_runs=2, measurement_runs=6)
    schedule = build_performance_schedule(
        _case(),
        profile,
        guard_runs=3,
        schedule_seed=817,
        forwards_per_window=4,
        acquisition_index=1,
        paired_execution_order="seeded_balanced_per_mode",
        forbidden_input_seeds={1234},
    )
    assert len(schedule.input_seeds) == len(set(schedule.input_seeds)) == 44
    assert all(invocation.forward_count == 4 for invocation in schedule.invocations)
    scored = [
        invocation
        for invocation in schedule.invocations
        if invocation.mode == PerformanceInvocationMode.SCORED
    ]
    assert (
        sum(
            invocation.execution_order.value == "candidate_then_reference"
            for invocation in scored
        )
        == 3
    )
    guards = [
        invocation
        for invocation in schedule.invocations
        if invocation.mode == PerformanceInvocationMode.GUARD
    ]
    assert all(
        invocation.guard_case_index is not None
        and 0 <= invocation.guard_case_index < invocation.forward_count
        for invocation in guards
    )
    assert all(
        "scored" not in invocation.case.case_id
        and "guard" not in invocation.case.case_id
        for invocation in schedule.invocations
    )


def test_performance_input_staging_preserves_values_structure_and_aliases() -> None:
    shared = torch.arange(24, dtype=torch.float32).reshape(4, 6)[:, ::2]
    inputs = (
        shared,
        {"nested": [shared, torch.tensor([1, 2], dtype=torch.int64)]},
        "metadata",
        torch.float32,
    )
    staged = _stage_inputs_for_worker(inputs)
    assert staged[0].device.type == "cpu"
    assert staged[0].dtype == shared.dtype
    assert staged[0].shape == shared.shape
    assert staged[0].stride() == shared.stride()
    assert torch.equal(staged[0], shared)
    assert staged[0] is staged[1]["nested"][0]
    assert staged[0].untyped_storage().data_ptr() != shared.untyped_storage().data_ptr()
    assert staged[1]["nested"][1].dtype == torch.int64
    assert staged[2] == "metadata"
    assert staged[3] is torch.float32


def test_worker_device_copy_preserves_values_strides_and_aliases() -> None:
    shared = torch.arange(24, dtype=torch.float32).reshape(4, 6)[:, ::2]
    inputs = (shared, {"same": shared}, torch.bfloat16)
    copied = _copy_inputs_to_device(
        inputs,
        torch.device("cpu"),
        torch.Tensor.to,
        torch.Tensor.stride,
        torch.empty_strided,
        torch.Tensor.copy_,
    )
    assert torch.equal(copied[0], shared)
    assert copied[0].stride() == shared.stride()
    assert copied[0] is copied[1]["same"]
    assert copied[0].untyped_storage().data_ptr() != shared.untyped_storage().data_ptr()
    assert copied[2] is torch.bfloat16


def test_unsafe_overlapping_and_pathological_strides_are_canonicalized() -> None:
    expanded = torch.arange(3, dtype=torch.float32).expand(4, 3)
    staged = _stage_inputs_for_worker((expanded,))[0]
    copied = _copy_inputs_to_device(
        (expanded,),
        torch.device("cpu"),
        torch.Tensor.to,
        torch.Tensor.stride,
        torch.empty_strided,
        torch.Tensor.copy_,
    )[0]
    assert torch.equal(staged, expanded)
    assert torch.equal(copied, expanded)
    assert staged.is_contiguous()
    assert copied.is_contiguous()
    assert _select_reconstruction_stride(
        torch.float32,
        [2, 2],
        [10**12, 1],
    ) == [2, 1]


def test_state_staging_moves_tensor_leaves_and_preserves_extra_state() -> None:
    tensor = torch.arange(8, dtype=torch.bfloat16)
    state = {
        "weight": tensor,
        "_extra_state": {
            "buffer": io.BytesIO(b"state-bytes"),
            "nested": [tensor, (3, "label")],
        },
    }
    staged = _stage_state_for_worker(state)
    assert staged.keys() == state.keys()
    assert staged["weight"].device.type == "cpu"
    assert staged["weight"].dtype == torch.bfloat16
    assert torch.equal(staged["weight"], tensor)
    assert staged["weight"] is staged["_extra_state"]["nested"][0]
    assert staged["_extra_state"]["buffer"].getvalue() == b"state-bytes"
    assert staged["_extra_state"]["buffer"] is not state["_extra_state"]["buffer"]


def test_native_guard_freezes_nested_noncontiguous_outputs_without_aliasing() -> None:
    timer = load_native_timer(require_cuda=False)
    source = torch.arange(24, dtype=torch.float32).reshape(4, 6)

    class Model(torch.nn.Module):
        def forward(self, value: torch.Tensor) -> dict[str, object]:
            return {
                "view": value[:, ::2],
                "nested": (value.sum(), [value.to(torch.int64)]),
            }

    result = timer.execute(
        Model(),
        (source,),
        mode="guard",
        device=torch.device("cpu"),
    )
    frozen = result.frozen_output
    assert isinstance(frozen, dict)
    assert torch.equal(frozen["view"], source[:, ::2])
    assert (
        frozen["view"].untyped_storage().data_ptr()
        != source.untyped_storage().data_ptr()
    )
    assert frozen["nested"][1][0].dtype == torch.int64
    source.fill_(-1)
    assert not torch.equal(frozen["view"], source[:, ::2])


def test_native_scored_metadata_ignores_layout_but_preserves_contract_metadata() -> (
    None
):
    timer = load_native_timer(require_cuda=False)
    source = torch.randn(3, 8)

    class Model(torch.nn.Module):
        def forward(self, value: torch.Tensor) -> torch.Tensor:
            return value[:, ::2]

    result = timer.execute(
        Model(),
        (source,),
        mode="scored",
        device=torch.device("cpu"),
    )
    assert result.elapsed_ms is not None and result.elapsed_ms > 0.0
    assert result.output_metadata == {
        "kind": "tensor",
        "shape": [3, 4],
        "dtype": "Float",
        "device": "cpu",
    }
    assert "stride" not in result.output_metadata
    assert "layout" not in result.output_metadata


def test_native_window_executes_distinct_inputs_and_normalizes_duration() -> None:
    timer = load_native_timer(require_cuda=False)

    class Model(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.observed: list[float] = []

        def forward(self, value: torch.Tensor) -> torch.Tensor:
            self.observed.append(float(value.item()))
            return value.square()

    model = Model()
    input_batches = tuple((torch.tensor(float(index)),) for index in range(1, 5))
    result = timer.execute_window(
        model,
        input_batches,
        mode="scored",
        guard_case_index=None,
        device=torch.device("cpu"),
    )
    assert model.observed == [1.0, 2.0, 3.0, 4.0]
    assert result.elapsed_ms is not None and result.elapsed_ms > 0.0
    assert isinstance(result.output_metadata, list)
    assert len(result.output_metadata) == len(input_batches)

    guard = timer.execute_window(
        model,
        input_batches,
        mode="guard",
        guard_case_index=2,
        device=torch.device("cpu"),
    )
    assert torch.equal(guard.frozen_output, torch.tensor(9.0))


def test_native_performance_packet_is_complete_authenticated_and_replayable() -> None:
    timer = load_native_timer(require_cuda=False)
    warmup_token = b"w" * 32
    scored_token = b"s" * 32
    guard_token = b"g" * 32
    collection_token = b"c" * 32
    mac_key = bytes(range(32))
    modes = {
        warmup_token: PerformanceInvocationMode.WARMUP,
        scored_token: PerformanceInvocationMode.SCORED,
        guard_token: PerformanceInvocationMode.GUARD,
    }
    timer._register_performance_plan(
        [
            (token, mode.value, 1, 0 if mode == PerformanceInvocationMode.GUARD else -1)
            for token, mode in modes.items()
        ],
        [(collection_token, mac_key, list(modes))],
    )

    class Model(torch.nn.Module):
        def forward(self, value: torch.Tensor) -> dict[str, object]:
            projected = value.square()
            return {"projected": projected, "summary": projected.sum(dim=-1)}

    model = Model()
    inputs = (torch.arange(12, dtype=torch.float32).reshape(3, 4),)
    for token in modes:
        timer._execute_token_deferred(model, (inputs,), token, -1)
    packet = timer._collect_performance_results(collection_token)
    decoded = decode_performance_packet(
        packet,
        mac_key=mac_key,
        expected_modes=modes,
    )
    assert decoded[warmup_token].elapsed_ms is None
    assert decoded[scored_token].elapsed_ms is not None
    assert decoded[scored_token].elapsed_ms > 0.0
    assert decoded[scored_token].output_metadata[0]["kind"] == "dict"
    frozen = decoded[guard_token].frozen_output
    assert torch.equal(frozen["projected"], inputs[0].square())
    assert torch.equal(frozen["summary"], inputs[0].square().sum(dim=-1))

    tampered = bytearray(packet)
    tampered[len(tampered) // 2] ^= 1
    with pytest.raises(
        WorkerProtocolError,
        match="authentication failed",
    ):
        decode_performance_packet(
            bytes(tampered),
            mac_key=mac_key,
            expected_modes=modes,
        )


def test_native_output_traversal_rejects_tensor_subclasses_before_dispatch() -> None:
    timer = load_native_timer(require_cuda=False)

    class DispatchSensitiveTensor(torch.Tensor):
        dispatch_count = 0

        @staticmethod
        def __new__(cls, value: torch.Tensor) -> "DispatchSensitiveTensor":
            return torch.Tensor._make_subclass(cls, value, False)

        @classmethod
        def __torch_dispatch__(cls, function, types, args=(), kwargs=None):
            cls.dispatch_count += 1
            raise AssertionError("trusted output traversal invoked subclass dispatch")

    class Model(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.output = DispatchSensitiveTensor(torch.ones(2, 3))

        def forward(self, value: torch.Tensor) -> torch.Tensor:
            return self.output

    with pytest.raises(ValueError, match="Tensor subclasses are not allowed"):
        timer.execute(
            Model(),
            (torch.ones(1),),
            mode="guard",
            device=torch.device("cpu"),
        )
    assert DispatchSensitiveTensor.dispatch_count == 0
