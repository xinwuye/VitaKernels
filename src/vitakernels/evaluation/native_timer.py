"""Host-owned native timing primitives for isolated candidate execution."""

from __future__ import annotations

import hashlib
import math
import os
import shutil
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

import torch
from torch.utils.cpp_extension import load


_SOURCE_PATH = Path(__file__).resolve().parent / "native" / "native_timer.cpp"


@contextmanager
def _ninja_on_build_path() -> Any:
    """Expose the current environment's declared ninja binary to PyTorch."""
    original_path = os.environ.get("PATH")
    if shutil.which("ninja") is not None:
        yield
        return
    environment_ninja = Path(sys.executable).resolve().parent / "ninja"
    if not environment_ninja.is_file() or not os.access(environment_ninja, os.X_OK):
        raise RuntimeError(
            "The native timer requires the declared ninja dependency, but no "
            "ninja executable is available in PATH or beside the active Python"
        )
    os.environ["PATH"] = (
        f"{environment_ninja.parent}{os.pathsep}{original_path}"
        if original_path
        else str(environment_ninja.parent)
    )
    try:
        yield
    finally:
        if original_path is None:
            os.environ.pop("PATH", None)
        else:
            os.environ["PATH"] = original_path


@dataclass(frozen=True)
class NativeExecutionResult:
    elapsed_ms: float | None
    output_metadata: Any | None
    frozen_output: Any | None


@dataclass(frozen=True)
class NativeTimer:
    """Captured native callables that candidate Python cannot monkey-patch."""

    uses_cuda: bool
    _execute: Callable[..., tuple[Any, Any, Any]]
    _execute_window: Callable[..., tuple[Any, Any, Any]]
    _execute_token_deferred: Callable[..., None]
    _register_performance_plan: Callable[..., None]
    _collect_performance_results: Callable[[bytes], bytes]
    _benchmark: Callable[..., list[float]]
    _synchronize: Callable[[int], None]
    _snapshot_output: Callable[[Any, int], Any]

    def execute(
        self,
        model: torch.nn.Module,
        inputs: tuple[Any, ...],
        *,
        mode: str,
        device: torch.device,
    ) -> NativeExecutionResult:
        expected_type = "cuda" if self.uses_cuda else "cpu"
        if device.type != expected_type:
            raise ValueError(
                f"Native timer was built for {expected_type}, not {device.type}"
            )
        if mode not in {"warmup", "scored", "guard"}:
            raise ValueError(f"Unsupported native execution mode: {mode!r}")
        device_index = device.index if device.type == "cuda" else -1
        if device.type == "cuda" and device_index is None:
            raise ValueError("CUDA execution requires an explicit device index")
        raw = self._execute(model, inputs, mode, device_index)
        if not isinstance(raw, tuple) or len(raw) != 3:
            raise RuntimeError("Native execution returned a malformed result")
        elapsed, metadata, frozen = raw
        if mode == "scored":
            if not isinstance(elapsed, (int, float)):
                raise RuntimeError("Scored execution omitted its elapsed time")
            elapsed = float(elapsed)
            if not math.isfinite(elapsed) or elapsed <= 0.0:
                raise RuntimeError("Scored execution returned an invalid duration")
            if metadata is None or frozen is not None:
                raise RuntimeError("Scored execution returned an invalid payload")
        elif mode == "guard":
            if elapsed is not None or metadata is not None or frozen is None:
                raise RuntimeError("Guard execution returned an invalid payload")
        elif elapsed is not None or metadata is not None or frozen is not None:
            raise RuntimeError("Warm-up execution returned an invalid payload")
        return NativeExecutionResult(
            elapsed_ms=elapsed,
            output_metadata=metadata,
            frozen_output=frozen,
        )

    def benchmark(
        self,
        model: torch.nn.Module,
        inputs: tuple[Any, ...],
        *,
        warmups: int,
        repetitions: int,
        device: torch.device,
    ) -> list[float]:
        expected_type = "cuda" if self.uses_cuda else "cpu"
        if device.type != expected_type:
            raise ValueError(
                f"Native timer was built for {expected_type}, not {device.type}"
            )
        device_index = device.index if device.type == "cuda" else -1
        if device.type == "cuda" and device_index is None:
            raise ValueError("CUDA timing requires an explicit device index")
        measurements = [
            float(value)
            for value in self._benchmark(
                model,
                inputs,
                warmups,
                repetitions,
                device_index,
            )
        ]
        if len(measurements) != repetitions:
            raise RuntimeError(
                "Native timer returned an unexpected number of measurements"
            )
        if any(not math.isfinite(value) or value < 0.0 for value in measurements):
            raise RuntimeError("Native timer returned an invalid duration")
        return measurements

    def execute_window(
        self,
        model: torch.nn.Module,
        input_batches: tuple[tuple[Any, ...], ...],
        *,
        mode: str,
        guard_case_index: int | None,
        device: torch.device,
    ) -> NativeExecutionResult:
        expected_type = "cuda" if self.uses_cuda else "cpu"
        if device.type != expected_type:
            raise ValueError(
                f"Native timer was built for {expected_type}, not {device.type}"
            )
        if not input_batches:
            raise ValueError("Native timing windows require at least one input batch")
        if not all(isinstance(inputs, tuple) for inputs in input_batches):
            raise TypeError("Every native timing-window input must be a tuple")
        if mode not in {"warmup", "scored", "guard"}:
            raise ValueError(f"Unsupported native execution mode: {mode!r}")
        if mode == "guard":
            if guard_case_index is None or not (
                0 <= guard_case_index < len(input_batches)
            ):
                raise ValueError("Guard timing windows require a valid case index")
        elif guard_case_index is not None:
            raise ValueError("Only guard timing windows accept a guard case index")
        device_index = device.index if device.type == "cuda" else -1
        if device.type == "cuda" and device_index is None:
            raise ValueError("CUDA execution requires an explicit device index")
        raw = self._execute_window(
            model,
            input_batches,
            mode,
            -1 if guard_case_index is None else guard_case_index,
            device_index,
        )
        if not isinstance(raw, tuple) or len(raw) != 3:
            raise RuntimeError("Native timing window returned a malformed result")
        elapsed, metadata, frozen = raw
        if mode == "scored":
            if not isinstance(elapsed, (int, float)):
                raise RuntimeError("Scored timing window omitted its elapsed time")
            elapsed = float(elapsed)
            if not math.isfinite(elapsed) or elapsed <= 0.0:
                raise RuntimeError("Scored timing window returned an invalid duration")
            if (
                not isinstance(metadata, list)
                or len(metadata) != len(input_batches)
                or frozen is not None
            ):
                raise RuntimeError("Scored timing window returned an invalid payload")
        elif mode == "guard":
            if elapsed is not None or metadata is not None or frozen is None:
                raise RuntimeError("Guard timing window returned an invalid payload")
        elif elapsed is not None or metadata is not None or frozen is not None:
            raise RuntimeError("Warm-up timing window returned an invalid payload")
        return NativeExecutionResult(
            elapsed_ms=elapsed,
            output_metadata=metadata,
            frozen_output=frozen,
        )

    def synchronize(self, device: torch.device) -> None:
        expected_type = "cuda" if self.uses_cuda else "cpu"
        if device.type != expected_type:
            raise ValueError(
                f"Native timer was built for {expected_type}, not {device.type}"
            )
        device_index = device.index if device.type == "cuda" else -1
        if device.type == "cuda" and device_index is None:
            raise ValueError("CUDA synchronization requires an explicit device index")
        self._synchronize(device_index)


@lru_cache(maxsize=2)
def load_native_timer(*, require_cuda: bool) -> NativeTimer:
    """Compile and load the trusted timer before untrusted candidate import."""
    if not _SOURCE_PATH.is_file():
        raise FileNotFoundError(f"Native timer source not found: {_SOURCE_PATH}")
    if require_cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA native timer requested, but CUDA is unavailable")

    source_digest = hashlib.sha256(_SOURCE_PATH.read_bytes()).hexdigest()[:16]
    backend = "cuda" if require_cuda else "cpu"
    module_name = f"_vitakernels_native_timer_{backend}_{source_digest}"
    with _ninja_on_build_path():
        extension = load(
            name=module_name,
            sources=[str(_SOURCE_PATH)],
            extra_cflags=[
                "-O3",
                "-std=c++17",
                f"-DVITAKERNELS_WITH_CUDA={int(require_cuda)}",
            ],
            with_cuda=require_cuda,
            verbose=False,
        )
    uses_cuda = bool(extension.uses_cuda)
    if uses_cuda != require_cuda:
        raise RuntimeError(
            f"Native timer backend mismatch: requested {backend}, got uses_cuda={uses_cuda}"
        )
    return NativeTimer(
        uses_cuda=uses_cuda,
        _execute=extension.execute,
        _execute_window=extension.execute_window,
        _execute_token_deferred=extension.execute_token_deferred,
        _register_performance_plan=extension.register_performance_plan,
        _collect_performance_results=extension.collect_performance_results,
        _benchmark=extension.benchmark,
        _synchronize=extension.synchronize,
        _snapshot_output=extension.snapshot_output,
    )
