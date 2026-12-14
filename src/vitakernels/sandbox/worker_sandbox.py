"""Launch a candidate interpreter with no host filesystem, PID, or network access."""

from __future__ import annotations

import hashlib
import json
import multiprocessing.connection
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import threading
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from vitakernels.sandbox.isolation import (
    Mount, PUBLIC_REPOSITORY_ENV, IsolationError, bubblewrap_command,
    build_public_repository, clean_environment, runtime_mounts,
)
from vitakernels.sandbox.level2_candidate_source import (
    CandidateSourceError, isolated_generated_source, isolated_source_filename,
)

_public_runtime = None
_public_lock = threading.Lock()
DIAGNOSTICS_ROOT_ENV = "VITAKERNELS_WORKER_DIAGNOSTICS_DIR"
_CRASH_LOG_TAIL_BYTES = 1024 * 1024
_CANDIDATE_PHASES = {"candidate_startup", "candidate_forward", "candidate_performance"}
_FATAL_SIGNALS = {
    "Aborted": signal.SIGABRT,
    "Floating point exception": signal.SIGFPE,
    "Segmentation fault": signal.SIGSEGV,
    "Bus error": signal.SIGBUS,
    "Illegal instruction": signal.SIGILL,
}
_ENVIRONMENT_FAILURES = {
    "memory_exhaustion": r"out of memory|cannot allocate memory|std::bad_alloc|oom.kill|oom-kill",
    "storage_failure": r"no space left on device|disk quota exceeded|read-only file system|input/output error",
    "dependency_failure": r"ModuleNotFoundError|cannot open shared object file|undefined symbol|PermissionError|permission denied",
    "device_failure": r"CUDA driver[^\n]*(?:error|fail|insufficient|mismatch)|driver shutting down|CUDA (?:error: )?initialization error|no CUDA-capable device|device has fallen off|NVRM: Xid|unrecoverable ECC",
    "scheduler_failure": r"slurmstepd:.*(?:error|cancel|kill)|NODE_FAIL|PREEMPTED|DUE TO TIME LIMIT",
}


def _candidate_source_identity(candidate_path: Path) -> dict | None:
    """Snapshot the read-only candidate source bundle before launching its worker."""
    try:
        if candidate_path.is_symlink() or not candidate_path.is_file():
            return None
        candidate = candidate_path.resolve()
        files = {}
        embedded_containers = {}
        for path in sorted(candidate.parent.rglob("*.py")):
            if path.is_symlink() or not path.resolve().is_relative_to(candidate.parent):
                return None
            source = path.read_bytes()
            resolved = str(path.resolve())
            files[resolved] = hashlib.sha256(source).hexdigest()
            generated = isolated_generated_source(source.decode("utf-8", errors="replace"))
            if generated is not None:
                filename = isolated_source_filename(resolved, generated)
                if filename in files or Path(filename).exists():
                    return None
                files[filename] = hashlib.sha256(generated.encode("utf-8")).hexdigest()
                embedded_containers[filename] = resolved
        if str(candidate) not in files:
            return None
        identity = {"entry_point": str(candidate), "source_sha256": files}
        if embedded_containers:
            identity["embedded_source_containers"] = embedded_containers
        return identity
    except (OSError, RuntimeError, SyntaxError, UnicodeError, CandidateSourceError):
        return None


def _fatal_current_thread_crash(text: str, *, exit_code: int) -> dict | None:
    # Only the last fatal event and its current thread can explain this exit.
    fatal = list(re.finditer(r"(?m)^Fatal Python error: ([^\n]+)\n", text))
    if not fatal:
        return None
    last = fatal[-1]
    signal_number = _FATAL_SIGNALS.get(last.group(1))
    if signal_number is None or exit_code not in (-signal_number, 128 + signal_number):
        return None
    trace = text[last.start():]
    # Faulthandler can list background threads before the crashing current thread.
    # Require one current-thread header and never combine frames across threads.
    current_threads = list(re.finditer(r"(?m)^Current thread\b", trace))
    if len(current_threads) != 1:
        return None
    stack = re.match(
        r"Current thread [^\n]+ \(most recent call first\):\n"
        r"((?:  File [^\n]+\n)+)", trace[current_threads[0].start():],
    )
    if stack is None:
        return None
    frames = re.findall(r'  File "([^"]+)", line \d+ in ([^\n]+)', stack.group(1))
    if not frames:
        return None
    return {
        "signal": signal.Signals(signal_number).name,
        "fatal_current_thread_frames": [list(frame) for frame in frames],
        "traceback": trace,
    }


def _candidate_compiler_crash(text: str, *, exit_code: int, identity: dict) -> dict | None:
    crash = _fatal_current_thread_crash(text, exit_code=exit_code)
    if crash is None:
        return None
    frames = crash["fatal_current_thread_frames"]
    backend, stage = frames[0]
    if not (
        backend.endswith(("/triton/compiler/backends/cuda.py", "/triton/backends/nvidia/compiler.py"))
        and stage in {"make_ttir", "make_ttgir", "make_llir", "make_ptx", "make_cubin"}
    ):
        return None
    compile_index = next((i for i, (path, name) in enumerate(frames)
                          if path.endswith("/triton/compiler/compiler.py") and name == "compile"), None)
    if compile_index is None:
        return None
    candidate_index = next((i for i, (path, _) in enumerate(frames)
                            if i > compile_index and path in identity["source_sha256"]), None)
    if candidate_index is None or not any(
        path.endswith("/vitakernels/sandbox/candidate_worker.py") and name == "_worker_main"
        for path, name in frames[candidate_index + 1:]
    ):
        return None
    return {
        **crash,
        "compiler_backend": backend,
        "compiler_stage": stage,
        "candidate_frame": frames[candidate_index][0],
    }


def _candidate_runtime_crash(text: str, *, exit_code: int, identity: dict) -> dict | None:
    crash = _fatal_current_thread_crash(text, exit_code=exit_code)
    if crash is None:
        return None
    frames = crash["fatal_current_thread_frames"]
    sources = identity["source_sha256"]
    if frames[0][0] not in sources:
        return None
    # Attribute only a direct candidate call chain. Compiler/import/driver/helper
    # frames outside this bundle are not evidence of a candidate runtime crash.
    for path, name in frames[1:]:
        if path.endswith("/vitakernels/sandbox/candidate_worker.py") and name == "_worker_main":
            return {**crash, "candidate_frame": frames[0][0]}
        if path in sources:
            continue
        if path.endswith("/torch/nn/modules/module.py") and name in {"_call_impl", "_wrapped_call_impl"}:
            continue
        return None
    return None


def _triton_layout_abort_trace(text: str, candidate_path: Path) -> str | None:
    """Recognize observed layout/type lowering aborts, not arbitrary EOFs or signals."""
    signatures = (
        r"unsupported layout conversion\n"
        r"UNREACHABLE executed at [^\n]*/TritonGPUToLLVM/ConvertLayoutOpToLLVM\.cpp:\d+!\n",
        r"(?m)^[^\n]*/TritonGPU/IR/Dialect\.cpp:\d+: [^\n]*"
        r"SliceEncodingAttr::getThreadsPerWarp\(\) const: Assertion "
        r"`parentThreadsPerWarp\.size\(\) == 2 && "
        r'"getThreadsPerWarp only implemented for 2D slice layout"\' failed\.\n',
        r"(?m)^[^\n]*error: invalid element type in packLLEElements\. "
        r"Expected 'i16' but got 'bf16'\n"
        r"[^\n]*error: 'llvm\.extractelement' op failed to verify that "
        r"result type matches vector element type\n"
        r"[^\n]*LLVM ERROR: Failed to translate TritonGPU to LLVM IR\.\n",
        r"(?m)^[^\n]*/TritonGPUToLLVM/ElementwiseOpToLLVM\.cpp:\d+: [^\n]*"
        r"TruncFOpConversion::createDestOps\([^\n]*Assertion "
        r"`inElemTy\.isF32\(\) && \"unsupported conversion\"' failed\.\n",
        r"(?m)^[^\n]*/Analysis/Allocation\.cpp:\d+: [^\n]*"
        r"mlir::triton::getCvtOrder\(mlir::Attribute, mlir::Attribute\): Assertion "
        r"`!\(srcMmaLayout && dstMmaLayout && !srcMmaLayout\.isAmpere\(\)\) && "
        r'"mma -> mma layout conversion is only supported on Ampere"\' failed\.\n',
    )
    matches = [match for pattern in signatures for match in re.finditer(pattern, text)]
    if not matches:
        return None
    trace = text[max(match.start() for match in matches):]
    if "Fatal Python error: Aborted\n" not in trace:
        return None
    return trace if _has_candidate_compiler_stack(trace, candidate_path) else None


def _triton_lowering_fpe_trace(text: str, candidate_path: Path) -> str | None:
    """Require the fatal thread to be inside Triton lowering of this candidate."""
    start = text.rfind("Fatal Python error: Floating point exception\n")
    if start < 0:
        return None
    trace = text[start:]
    if not re.match(
        r"Fatal Python error: Floating point exception\n\s*"
        r"Current thread [^\n]+ \(most recent call first\):\n"
        r'  File "[^"\n]*/triton/compiler/backends/cuda\.py", line \d+ in make_llir\n',
        trace,
    ):
        return None
    return trace if _has_candidate_compiler_stack(trace, candidate_path) else None


def _has_candidate_compiler_stack(trace: str, candidate_path: Path) -> bool:
    stack = re.search(
        r"Current thread [^\n]+ \(most recent call first\):\n((?:  File [^\n]+\n)+)",
        trace,
    )
    if stack is None:
        return False
    frames = re.findall(r'  File "([^"]+)", line \d+ in ([^\n]+)', stack.group(1))
    candidate_root = candidate_path.resolve().parent
    predicates = (
        lambda path, name: path.endswith("/triton/compiler/backends/cuda.py") and name == "make_llir",
        lambda path, name: path.endswith("/triton/compiler/compiler.py") and name == "compile",
        lambda path, name: Path(path).resolve().is_relative_to(candidate_root) and Path(path).suffix == ".py",
        lambda path, name: path.endswith("/vitakernels/sandbox/candidate_worker.py") and name == "_worker_main",
    )
    position = 0
    for path, name in frames:
        if predicates[position](path, name):
            position += 1
            if position == len(predicates):
                break
    return position == len(predicates)


def _utc_now():
    return datetime.now(timezone.utc).isoformat()


def _write_diagnostics(path, payload):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, path)


def public_runtime(repository: Path) -> Path:
    configured = os.environ.get(PUBLIC_REPOSITORY_ENV)
    if configured:
        path = Path(configured).resolve()
        if not (path / "public_runtime_manifest.json").is_file():
            raise IsolationError("Missing committed public runtime inventory")
        return path
    global _public_runtime
    with _public_lock:
        if _public_runtime is None:
            _public_runtime = tempfile.TemporaryDirectory(prefix="skb-public-")
            build_public_repository(repository, Path(_public_runtime.name) / "repo")
        return Path(_public_runtime.name) / "repo"


class SandboxProcess:
    """The small Process interface consumed by CandidateWorker."""

    def __init__(self, process, temporary, stderr, diagnostics_path, *, candidate_identity=None):
        self.process, self.temporary, self.stderr = process, temporary, stderr
        self.diagnostics_path = diagnostics_path
        self._closed = False
        self._diagnostics = {
            "schema_version": 1,
            "started_at": _utc_now(),
            "pid": process.pid,
            "exit_code_scope": "launcher_process",
            "stdout_stderr_path": str(Path(stderr.name).resolve()),
            "termination_requested_by_host": False,
            "host_signals_sent": [],
            "candidate_identity": candidate_identity,
        }
        self._save_diagnostics()

    def _save_diagnostics(self):
        exit_code = self.process.poll()
        signal_number = -exit_code if exit_code is not None and exit_code < 0 else None
        self._diagnostics.update({
            "observed_at": _utc_now(),
            "exit_code": exit_code,
            "signal_number": signal_number,
            "signal_name": signal.Signals(signal_number).name if signal_number else None,
        })
        if exit_code is not None:
            self._diagnostics.setdefault("exit_observed_at", _utc_now())
        try:
            _write_diagnostics(self.diagnostics_path, self._diagnostics)
        except OSError as error:
            self._diagnostics["persistence_error"] = str(error)
        return {**self._diagnostics, "metadata_path": str(self.diagnostics_path)}

    def record_failure(self, error, *, phase):
        self._diagnostics.setdefault("failure", {
            "observed_at": _utc_now(),
            "phase": phase,
            "error_type": f"{type(error).__module__}.{type(error).__name__}",
            "message": str(error),
            "exit_code_when_observed": self.process.poll(),
        })
        return self._save_diagnostics()

    def candidate_failure_evidence(self, candidate_path: Path, *, phase: str):
        # EOF can arrive just before bubblewrap reports its child's exit status.
        # Wait for a natural exit; never send a signal to obtain this verdict.
        self.join(timeout=1.0)
        diagnostics = self._save_diagnostics()
        verdict = {"rule_id": "candidate-compiler-phase-identity-crash-v2", "phase": phase}
        self._diagnostics["compiler_failure_audit"] = verdict

        def defer(reason):
            verdict.update(disposition="infrastructure_unresolved", reason=reason)
            self._save_diagnostics()
            return None
        identity = diagnostics.get("candidate_identity")
        if phase not in _CANDIDATE_PHASES:
            return defer("outside_candidate_execution_phase")
        if identity is None or identity != _candidate_source_identity(candidate_path):
            return defer("candidate_source_identity_missing_or_changed")
        fatal_codes = {code for number in _FATAL_SIGNALS.values() for code in (-number, 128 + number)}
        fpe_codes = (-signal.SIGFPE, 128 + signal.SIGFPE)
        if (
            diagnostics["exit_code"] not in fatal_codes
            or diagnostics["termination_requested_by_host"]
            or diagnostics["host_signals_sent"]
        ):
            return defer("no_natural_supported_fatal_exit")
        with Path(diagnostics["stdout_stderr_path"]).open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            handle.seek(max(0, handle.tell() - _CRASH_LOG_TAIL_BYTES))
            text = handle.read(_CRASH_LOG_TAIL_BYTES).decode("utf-8", errors="replace")
        exclusions = [name for name, pattern in _ENVIRONMENT_FAILURES.items()
                      if re.search(pattern, text, re.IGNORECASE)]
        verdict["environment_exclusion_matches"] = exclusions
        if exclusions:
            return defer("environment_failure_evidence")
        crash = _candidate_compiler_crash(text, exit_code=diagnostics["exit_code"], identity=identity)
        if crash is None and phase in {"candidate_forward", "candidate_performance"}:
            runtime_crash = _candidate_runtime_crash(
                text, exit_code=diagnostics["exit_code"], identity=identity,
            )
            if runtime_crash is not None:
                classification_id = "candidate-runtime-phase-identity-crash-v1"
                verdict.update(
                    rule_id=classification_id,
                    classification_id=classification_id,
                    disposition="candidate_runtime_failure",
                    candidate_identity_verified=True,
                    **{key: value for key, value in runtime_crash.items() if key != "traceback"},
                )
                del self._diagnostics["compiler_failure_audit"]
                self._diagnostics["runtime_failure_audit"] = verdict
                return {
                    "failure_kind": "candidate_runtime_failed",
                    "classification_id": classification_id,
                    "worker_diagnostics": self._save_diagnostics(),
                    "traceback": runtime_crash["traceback"],
                }
        if crash is None:
            return defer("no_matching_fatal_current_candidate_compiler_stack")
        verdict.update(
            disposition="candidate_compilation_failure",
            candidate_identity_verified=True,
            **{key: value for key, value in crash.items() if key != "traceback"},
        )
        # Preserve historical labels for existing report consumers. These signatures
        # no longer decide whether a new compiler assertion is candidate feedback.
        floating_point_exception = diagnostics["exit_code"] in fpe_codes
        legacy_trace = (
            _triton_lowering_fpe_trace(text, candidate_path)
            if floating_point_exception
            else _triton_layout_abort_trace(text, candidate_path)
        )
        if legacy_trace is not None and legacy_trace.count("Fatal Python error:") != 1:
            legacy_trace = None
        trace = legacy_trace or crash["traceback"]
        if legacy_trace is None:
            classification_id = "candidate-compiler-phase-identity-crash-v2"
        elif floating_point_exception:
            classification_id = "triton-lowering-native-fpe-v1"
        elif trace.startswith("unsupported layout conversion\n"):
            classification_id = "triton-layout-conversion-native-abort-v1"
        elif "invalid element type in packLLEElements." in trace.splitlines()[0]:
            classification_id = "triton-llvm-element-type-native-abort-v1"
        elif "TruncFOpConversion::createDestOps" in trace.splitlines()[0]:
            classification_id = "triton-truncf-conversion-native-abort-v1"
        elif "mlir::triton::getCvtOrder" in trace.splitlines()[0]:
            classification_id = "triton-mma-layout-native-abort-v1"
        else:
            classification_id = "triton-slice-layout-native-abort-v1"
        verdict["classification_id"] = classification_id
        return {
            "classification_id": classification_id,
            "worker_diagnostics": self._save_diagnostics(),
            "traceback": trace,
        }

    @property
    def pid(self):
        return self.process.pid

    @property
    def exitcode(self):
        return self.process.poll()

    def is_alive(self):
        return self.process.poll() is None

    def join(self, timeout=None):
        try:
            self.process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            return
        self._save_diagnostics()
        if not self._closed:
            self.temporary.cleanup()
            self.stderr.close()
            self._closed = True

    def terminate(self):
        exit_code = self.process.poll()
        self._diagnostics["exit_code_before_host_termination"] = exit_code
        if exit_code is not None:
            self._save_diagnostics()
            return
        self._diagnostics["termination_requested_by_host"] = True
        self._diagnostics["host_signals_sent"].append({
            "signal": "SIGTERM", "requested_at": _utc_now(),
        })
        self._save_diagnostics()
        self.process.terminate()
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self._diagnostics["host_signals_sent"].append({
                "signal": "SIGKILL", "requested_at": _utc_now(),
            })
            self._save_diagnostics()
            self.process.kill()
            self.process.wait()
        self._save_diagnostics()

    def kill(self):
        exit_code = self.process.poll()
        self._diagnostics["exit_code_before_host_termination"] = exit_code
        if exit_code is None:
            self._diagnostics["termination_requested_by_host"] = True
            self._diagnostics["host_signals_sent"].append({
                "signal": "SIGKILL", "requested_at": _utc_now(),
            })
            self._save_diagnostics()
            self.process.kill()
            self.process.wait()
        self._save_diagnostics()


def launch_worker(configuration, *, diagnostics_root: str | Path | None = None):
    repository = Path(__file__).resolve().parents[3]
    temporary = tempfile.TemporaryDirectory(prefix="skb-worker-", dir="/tmp")
    root = Path(temporary.name)
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind(str(root / "ipc.sock"))
    listener.listen(1)
    listener.settimeout(90)
    payload = asdict(configuration)
    payload["synchronization_policy"] = configuration.synchronization_policy.model_dump(mode="json")
    (root / "configuration.json").write_text(json.dumps(payload))
    environment = clean_environment(os.environ, repository=repository)
    mounts = [Mount(public_runtime(repository), repository)]
    mounts.extend(runtime_mounts(os.environ, [sys.executable]))
    mounts.append(Mount(Path(configuration.candidate_path).parent, Path(configuration.candidate_path).parent))
    if configuration.trusted_initialization_path:
        reference = Path(configuration.trusted_initialization_path).parent
        mounts.append(Mount(reference, reference))
    mounts.append(Mount(root, Path("/run/worker")))
    command = bubblewrap_command(
        [sys.executable, "-X", "faulthandler", "-m", "vitakernels.sandbox.worker_sandbox"],
        mounts=mounts, cwd=repository, environment=os.environ,
        gpu=configuration.device.startswith("cuda"),
    )
    diagnostics_root = diagnostics_root or os.environ.get(DIAGNOSTICS_ROOT_ENV)
    if diagnostics_root:
        Path(diagnostics_root).mkdir(parents=True, exist_ok=True)
    # This directory is host-only and is not a mount in the candidate sandbox.
    diagnostics_dir = Path(tempfile.mkdtemp(prefix="skb-worker-diagnostics-", dir=diagnostics_root))
    diagnostics_path = diagnostics_dir / "process.json"
    stderr = (diagnostics_dir / "stdout_stderr.log").open("w+b")
    process = None
    managed = None
    try:
        candidate_identity = _candidate_source_identity(Path(configuration.candidate_path))
        process = subprocess.Popen(command, env=environment, stdin=subprocess.DEVNULL,
                                   stdout=stderr, stderr=stderr, close_fds=True)
        managed = SandboxProcess(
            process, temporary, stderr, diagnostics_path, candidate_identity=candidate_identity,
        )
        connection, _ = listener.accept()
        return (multiprocessing.connection.Connection(connection.detach()),
                managed)
    except Exception as error:
        if managed is not None:
            managed.record_failure(error, phase="startup_connection")
        if process is not None:
            if managed is not None:
                managed.kill()
            else:
                process.kill()
                process.wait()
        else:
            _write_diagnostics(diagnostics_path, {
                "schema_version": 1, "observed_at": _utc_now(), "pid": None,
                "exit_code": None, "signal_number": None,
                "stdout_stderr_path": str(Path(stderr.name).resolve()),
                "failure": {"phase": "process_launch", "message": str(error)},
                "termination_requested_by_host": False,
            })
        stderr.seek(0)
        detail = stderr.read(8192).decode("utf-8", errors="replace")
        if managed is not None:
            managed.join()
        else:
            stderr.close()
            temporary.cleanup()
        raise IsolationError(
            f"Isolated worker startup failed: {error}; {detail}; diagnostics: {diagnostics_path}"
        ) from error
    finally:
        listener.close()


def main():
    from vitakernels.sandbox.candidate_worker import _WorkerConfiguration, _worker_main
    from vitakernels.evaluation.schema import ParameterSynchronizationPolicy

    payload = json.loads(Path("/run/worker/configuration.json").read_text())
    payload["synchronization_policy"] = ParameterSynchronizationPolicy.model_validate(payload["synchronization_policy"])
    payload["excluded_import_roots"] = tuple(payload["excluded_import_roots"])
    channel = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    channel.connect("/run/worker/ipc.sock")
    _worker_main(multiprocessing.connection.Connection(channel.detach()), _WorkerConfiguration(**payload))


if __name__ == "__main__":
    main()
