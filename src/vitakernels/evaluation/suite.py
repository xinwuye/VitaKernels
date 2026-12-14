"""Suite-level task discovery without coupling the evaluator to one task layout."""

from __future__ import annotations

import shutil
import sys
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Literal

from vitakernels.evaluation.io import load_task_contract
from vitakernels.evaluation.schema import TaskContract


SuiteName = Literal["level1", "level2"]


@dataclass(frozen=True)
class SuiteDefinition:
    name: SuiteName
    repository_root: Path
    source_root: Path
    benchmark_root: Path
    expected_task_count: int
    task_format: Literal["single_python_file"]
    candidate_entry_module: str
    runtime_import_roots: tuple[Path, ...] = ()

    @property
    def protocol_path(self) -> Path:
        return self.benchmark_root / "evaluation_protocol.yaml"

    @property
    def case_pack_manifest_path(self) -> Path:
        return self.benchmark_root / "case_packs" / "manifest.yaml"


@dataclass(frozen=True)
class SuiteTask:
    suite: SuiteDefinition
    task_id: str
    source_path: Path
    support_dir: Path
    contract_path: Path
    generator_path: Path
    reference_roots: tuple[Path, ...]

    @property
    def candidate_entry_module(self) -> str:
        return self.suite.candidate_entry_module


def get_suite_definition(
    name: SuiteName,
    repository_root: str | Path,
) -> SuiteDefinition:
    repository = Path(repository_root).resolve()
    if name not in ("level1", "level2"):
        raise ValueError(f"Unsupported suite: {name!r}")
    return SuiteDefinition(
        name=name,
        repository_root=repository,
        source_root=repository / "tasks" / name,
        benchmark_root=repository / "protocols" / name,
        expected_task_count=36 if name == "level1" else 72,
        task_format="single_python_file",
        candidate_entry_module="candidate.py",
        runtime_import_roots=(repository / "third_party" / "rfdiffusion_se3_transformer",) if name == "level2" else (),
    )


def install_suite_runtime_import_roots(suite: SuiteDefinition) -> None:
    """Install public source dependencies needed by a suite's task modules."""
    missing = [path for path in suite.runtime_import_roots if not path.is_dir()]
    if missing:
        raise FileNotFoundError(
            "Suite runtime import roots are missing: "
            + ", ".join(str(path) for path in missing)
        )
    for root in reversed(suite.runtime_import_roots):
        rendered = str(root)
        if rendered not in sys.path:
            sys.path.insert(0, rendered)


def _discover_single_file_tasks(suite: SuiteDefinition) -> dict[str, SuiteTask]:
    if not suite.source_root.is_dir():
        raise FileNotFoundError(f"{suite.name} source root not found: {suite.source_root}")
    tasks: dict[str, SuiteTask] = {}
    for source_path in sorted(suite.source_root.rglob("reference.py")):
        if "__pycache__" in source_path.parts:
            continue
        relative = source_path.relative_to(suite.source_root)
        task_id = relative.parent.as_posix()
        support_dir = source_path.parent
        tasks[task_id] = SuiteTask(
            suite=suite,
            task_id=task_id,
            source_path=source_path.resolve(),
            support_dir=support_dir.resolve(),
            contract_path=(support_dir / "input_contract.yaml").resolve(),
            generator_path=(support_dir / "inputs.py").resolve(),
            reference_roots=(source_path.parent.resolve(),),
        )
    return tasks


def discover_suite_tasks(suite: SuiteDefinition) -> dict[str, SuiteTask]:
    tasks = _discover_single_file_tasks(suite)
    if len(tasks) != suite.expected_task_count:
        raise RuntimeError(
            f"Expected {suite.expected_task_count} {suite.name} tasks, found {len(tasks)}"
        )
    return tasks


def discover_suite_contracts(
    suite: SuiteDefinition,
    *,
    require_release_ready: bool = True,
) -> tuple[dict[str, TaskContract], dict[str, SuiteTask]]:
    tasks = discover_suite_tasks(suite)
    contracts: dict[str, TaskContract] = {}
    for task_id, task in tasks.items():
        contract = load_task_contract(
            task.contract_path,
            require_release_ready=require_release_ready,
        )
        if contract.task_id != task_id:
            raise ValueError(
                f"Contract task_id mismatch at {task.contract_path}: "
                f"expected {task_id!r}, got {contract.task_id!r}"
            )
        if contract.model.module != "task.py":
            raise ValueError(
                f"Normalized task module must be task.py for {task_id}, "
                f"got {contract.model.module!r}"
            )
        if contract.generator.module != "input_generator.py":
            raise ValueError(
                f"Normalized generator module must be input_generator.py for {task_id}, "
                f"got {contract.generator.module!r}"
            )
        contracts[task_id] = contract
    return contracts, tasks


@contextmanager
def normalized_task_directory(task: SuiteTask) -> Iterator[Path]:
    """Expose either suite layout through the evaluator's task-directory ABI."""
    with tempfile.TemporaryDirectory(prefix=f"vitakernels-{task.suite.name}-task-") as raw:
        directory = Path(raw)
        shutil.copy2(task.source_path, directory / "task.py")
        shutil.copy2(task.contract_path, directory / "input_contract.yaml")
        shutil.copy2(task.generator_path, directory / "input_generator.py")
        yield directory
