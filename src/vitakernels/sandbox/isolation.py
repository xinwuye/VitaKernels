"""Fail-closed Linux namespaces and an explicit development-only filesystem."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

from vitakernels.sandbox.suite_selection import SUITE_ENV, active_suite

ISOLATION_POLICY = f"{active_suite()}-os-boundary-v1"
BROKER_SOCKET_ENV = "VITAKERNELS_BROKER_SOCKET"
PUBLIC_REPOSITORY_ENV = "VITAKERNELS_PUBLIC_REPOSITORY"


class IsolationError(RuntimeError):
    pass


@dataclass(frozen=True)
class Mount:
    source: Path
    destination: Path
    writable: bool = False
    device: bool = False


WORKER_FILES = (
    "src/vitakernels/sandbox/candidate_worker.py", "src/vitakernels/sandbox/ipc.py",
    "src/vitakernels/sandbox/worker_sandbox.py",
    "src/vitakernels/sandbox/__init__.py", "src/vitakernels/sandbox/isolation.py",
    "src/vitakernels/sandbox/level2_candidate_source.py", "src/vitakernels/sandbox/suite_selection.py",
)
_EXCLUDED_PARTS = {
    ".git", "community", "cli", ".vitakernels", "__pycache__", ".venv", "venv", ".pytest_cache",
    ".ruff_cache", "unit_tests", "tests", "results", "runs", "logs",
    "audits", "integrity_audits", "node_modules", ".DS_Store",
}
_SOURCE_SUFFIXES = {
    ".py", ".pyi", ".c", ".cc", ".cpp", ".cu", ".cuh", ".h", ".hpp",
    ".json", ".yaml", ".yml", ".toml", ".md", ".txt", ".lock", ".sh",
    ".cfg", ".ini", ".jinja", ".jinja2", ".j2", ".in", ".cmake",
}


def build_public_repository(repository: Path, destination: Path) -> dict:
    """Only the interpreter package and worker helpers are needed for evaluation."""
    return copy_runtime(repository, destination, (
        "src/vitakernels", "third_party/rfdiffusion_se3_transformer/se3_transformer",
    ), WORKER_FILES)


def copy_runtime(repository: Path, destination: Path, trees: tuple[str, ...],
                 public_files: tuple[str, ...]) -> dict:
    """Materialize a trusted file allowlist, never an entire checkout."""
    repository = repository.resolve()
    destination.mkdir(parents=True, exist_ok=False)
    paths: set[Path] = set()
    for name in trees:
        source = repository / name
        if not source.is_dir():
            continue
        for root, dirs, files in os.walk(source, followlinks=False):
            dirs[:] = sorted(d for d in dirs if d not in _EXCLUDED_PARTS
                             and not (Path(root) / d).is_symlink())
            for filename in files:
                path = Path(root) / filename
                if path.suffix in _SOURCE_SUFFIXES or filename in {"Makefile", "LICENSE"}:
                    paths.add(path)
    paths.update(repository / name for name in public_files)
    inventory = []
    for path in sorted(paths):
        if not path.exists():
            if str(path.relative_to(repository)) in public_files:
                raise IsolationError(f"Missing public runtime file: {path}")
            continue
        relative = path.relative_to(repository)
        if any(part in _EXCLUDED_PARTS for part in relative.parts):
            continue
        if path.is_symlink() or not path.is_file():
            raise IsolationError(f"Public runtime cannot contain a link: {relative}")
        if path.name == "final_evaluation.yaml":
            raise IsolationError(f"Hidden case pack in public allowlist: {relative}")
        content = path.read_bytes()
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        target.chmod(0o555 if path.stat().st_mode & 0o111 else 0o444)
        inventory.append({"path": str(relative), "sha256": hashlib.sha256(content).hexdigest()})
    record = {"policy": ISOLATION_POLICY, "files": inventory}
    (destination / "public_runtime_manifest.json").write_text(json.dumps(record, sort_keys=True))
    return record


def clean_environment(environment: Mapping[str, str], *, repository: Path) -> dict[str, str]:
    allowed = {
        "PATH", "LD_LIBRARY_PATH", "LIBRARY_PATH", "CPATH", "CPLUS_INCLUDE_PATH",
        "CUDA_HOME", "CUDA_PATH", "CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES",
        "TORCH_CUDA_ARCH_LIST", "CMAKE_CUDA_ARCHITECTURES", "CUDAARCHS",
        "CC", "CXX", "CUDAHOSTCXX", "CUDACXX", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
        "VITAKERNELS_LLM_TIMEOUT_SECONDS", "VITAKERNELS_SEARCH_STARTED_MONOTONIC_NS",
        "VITAKERNELS_SEARCH_EVALUATION_ROOT", "VITAKERNELS_SEARCH_AGENT",
        "VITAKERNELS_SEARCH_TASK_ID", "VITAKERNELS_SEARCH_START_MARKER",
        "VITAKERNELS_SEARCH_TIMELINE", "VITAKERNELS_SEARCH_CANDIDATE_ARCHIVE",
        "VITAKERNELS_TRUSTED_CHECKPOINT_DIR", "VITAKERNELS_TRUSTED_CHECKPOINT_AGENT",
        "VITAKERNELS_TRUSTED_CHECKPOINT_TASK_ID", BROKER_SOCKET_ENV,
        SUITE_ENV,
    }
    result = {key: value for key, value in environment.items() if key in allowed}
    result.update({
        "HOME": "/home/agent", "TMPDIR": "/tmp", "LANG": "C.UTF-8",
        "PATH": result.get("PATH", "/usr/bin:/bin"),
        "PYTHONPATH": os.pathsep.join((str(repository / "src"),
                                      str(repository / "third_party/rfdiffusion_se3_transformer"))),
        "PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1",
        "WANDB_MODE": "disabled", "HF_HUB_OFFLINE": "1", "UV_OFFLINE": "1",
        "CUDA_CACHE_PATH": "/tmp/cuda_cache", "TRITON_CACHE_DIR": "/tmp/triton_cache",
        "TORCH_EXTENSIONS_DIR": "/tmp/torch_extensions",
        "AUTOKERNEL_CUDA_CACHE_DIR": "/tmp/autokernel_cuda",
        "VITAKERNELS_AGENT_CACHE_ROOT": "/tmp/agent_cache",
    })
    return result


def runtime_mounts(environment: Mapping[str, str], executables: Iterable[str]) -> list[Mount]:
    """Only interpreter/compiler installation prefixes, not user homes or data roots."""
    prefixes = {Path(sys.prefix), Path(sys.base_prefix)}
    for executable in executables:
        path = Path(shutil.which(executable) or executable).absolute()
        for value in (path, path.resolve()):
            if "bin" in value.parts:
                prefixes.add(Path(*value.parts[:value.parts.index("bin")]))
    for key in ("CUDA_HOME", "CUDA_PATH"):
        if environment.get(key):
            prefixes.add(Path(environment[key]))
    for key in ("PATH", "LD_LIBRARY_PATH", "LIBRARY_PATH", "CPATH", "CPLUS_INCLUDE_PATH"):
        for value in environment.get(key, "").split(os.pathsep):
            path = Path(value)
            if not value or not path.is_absolute() or not path.exists():
                continue
            if path.parts[:2] in {("/", "usr"), ("/", "lib"), ("/", "lib64"), ("/", "bin"), ("/", "sbin")}:
                continue
            if path.name in {"bin", "lib", "lib64", "include"}:
                parent = path.parent
                # A module installation or named virtualenv, never ~/.local or a home.
                if str(parent).startswith("/share/") or any(
                    part in parent.parts for part in ("envs", "tools", "cuda", "gcc")
                ):
                    prefixes.add(parent)
    mounts = []
    for path in sorted(prefixes):
        if path == Path("/usr") or Path("/usr") in path.parents:
            continue
        if not path.is_absolute() or len(path.parts) < 3 or path == Path.home():
            raise IsolationError(f"Unsafe runtime prefix: {path}")
        if path.exists():
            mounts.append(Mount(path.resolve(), path))
            if path.resolve() != path:
                mounts.append(Mount(path.resolve(), path.resolve()))
    return mounts


def bubblewrap_command(
    command: list[str], *, mounts: Iterable[Mount], cwd: Path,
    environment: Mapping[str, str], gpu: bool = True,
) -> list[str]:
    if sys.platform != "linux":
        raise IsolationError("OS isolation requires Linux; no unconfined fallback")
    executable = shutil.which("bwrap")
    if not executable:
        raise IsolationError("bubblewrap is required; refusing unconfined execution")
    args = [executable, "--die-with-parent", "--new-session", "--unshare-user",
            "--unshare-pid", "--unshare-ipc", "--unshare-net", "--unshare-uts",
            "--cap-drop", "ALL"]
    for name in ("/usr", "/bin", "/sbin", "/lib", "/lib64"):
        if Path(name).exists():
            args.extend(("--ro-bind", name, name))
    for name in ("/etc/ld.so.cache", "/etc/ld.so.conf", "/etc/ld.so.conf.d", "/etc/alternatives", "/etc/localtime"):
        if Path(name).exists():
            args.extend(("--ro-bind", name, name))
    args.extend(("--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
                 "--dir", "/home/agent", "--dir", "/run"))
    if gpu:
        devices = [Path("/dev/nvidiactl"), Path("/dev/nvidia-uvm"), Path("/dev/nvidia-uvm-tools")]
        physical = environment.get("SLURM_JOB_GPUS", "")
        if physical and all(item.isdecimal() for item in physical.split(",")):
            devices.extend(Path(f"/dev/nvidia{item}") for item in physical.split(","))
        else:
            # The Slurm device cgroup remains in force; a bind cannot grant device access.
            devices.extend(p for p in Path("/dev").glob("nvidia[0-9]*") if p.name[6:].isdecimal())
        devices.extend(Path("/dev/nvidia-caps").glob("nvidia-cap*"))
        for path in devices:
            if path.exists() and stat.S_ISCHR(path.stat().st_mode):
                args.extend(("--dev-bind", str(path), str(path)))
        # Driver metadata is required by libcuda; this does not expose host PIDs.
        for name in ("/proc/driver/nvidia", "/sys/devices", "/sys/bus/pci", "/sys/class/drm"):
            if Path(name).exists():
                args.extend(("--ro-bind", name, name))
        for path in sorted(Path("/sys/module").glob("nvidia*")):
            if path.is_dir():
                args.extend(("--ro-bind", str(path), str(path)))
    seen = set()
    for mount in mounts:
        source, target = mount.source.absolute(), mount.destination.absolute()
        if target == Path("/") or target in {Path("/data"), Path("/share"), Path("/home"), Path("/proc"), Path("/run")}:
            raise IsolationError(f"Overbroad sandbox mount: {target}")
        if not source.exists():
            raise IsolationError(f"Sandbox mount source is missing: {source}")
        key = (source, target, mount.writable, mount.device)
        if key in seen:
            continue
        seen.add(key)
        args.extend(("--dev-bind" if mount.device else "--bind" if mount.writable else "--ro-bind", str(source), str(target)))
    args.extend(("--chdir", str(cwd), "--", *command))
    return args


def sandbox_prepared_directory(path: Path) -> bool:
    """The only precreated artifact entries are externally owned read-only mounts."""
    return bool(os.environ.get(BROKER_SOCKET_ENV)) and path.is_dir() and {
        entry.name for entry in path.iterdir()
    } == {"search_evaluations", "trusted_checkpoint"}


def deferred_pipeline(candidate_dir: str | Path) -> dict[str, str] | None:
    if not os.environ.get(BROKER_SOCKET_ENV):
        return None
    return {"candidate_directory": str(Path(candidate_dir).resolve()),
            "status": "pending_trusted_finalization", "isolation_policy": ISOLATION_POLICY}
