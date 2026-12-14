"""Materialization and integrity checks for agent-visible development workspaces."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Literal

from pydantic import Field

from vitakernels.evaluation.io import file_digest, load_case_pack, write_case_pack
from vitakernels.evaluation.schema import CasePack, EvaluationSetName, NonEmptyStr, StrictModel
from vitakernels.evaluation.suite import SuiteTask


class AgentWorkspaceManifest(StrictModel):
    schema_version: int = Field(default=3, ge=2, le=3)
    suite_name: Literal["level1", "level2"]
    task_format: Literal["single_python_file"]
    task_id: NonEmptyStr
    task_path: NonEmptyStr
    candidate_path: NonEmptyStr
    candidate_entry_module: NonEmptyStr
    candidate_initialization: Literal[
        "host_arguments",
        "candidate_task_function",
        "trusted_reference_task_function",
    ] = "host_arguments"
    candidate_directory_is_mutable: bool
    protocol_path: NonEmptyStr
    development_pack_path: NonEmptyStr
    evaluator_path: NonEmptyStr
    allowed_evaluation_sets: tuple[EvaluationSetName, ...]
    final_evaluation_data_included: bool
    file_sha256: dict[NonEmptyStr, str]


def _copy_task(source: Path, destination: Path) -> None:
    shutil.copytree(
        source,
        destination,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
    )


def _copy_notices(repository: Path, output: Path) -> None:
    # A standalone workspace may be shared without the checkout it came from.
    index = Path("LICENSES/manifest.json")
    if not (repository / index).exists() and not (repository / "THIRD_PARTY.md").exists():
        return  # Historical internal layouts predate the distribution inventory.
    for relative in (index, Path("THIRD_PARTY.md"), Path("LICENSE")):
        (output / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(repository / relative, output / relative)
    for record in json.loads((output / index).read_bytes()).values():
        path = Path(record["path"])
        if not (path.parent == Path("LICENSES") and path.suffix == ".txt"
                or str(path) in {"third_party/rfdiffusion_se3_transformer/LICENSE",
                                 "third_party/rfdiffusion_se3_transformer/NOTICE"}):
            raise ValueError(f"Unexpected notice path: {path}")
        source = repository / path
        if source.resolve() != source or file_digest(source) != record["sha256"]:
            raise ValueError(f"Notice integrity mismatch: {path}")
        (output / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, output / path)


def _inventory(root: Path, *, excluded_roots: tuple[str, ...] = ()) -> dict[str, str]:
    inventory: dict[str, str] = {}
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        relative = path.relative_to(root).as_posix()
        if relative == "workspace_manifest.json":
            continue
        if relative.split("/", maxsplit=1)[0] in excluded_roots:
            continue
        inventory[relative] = file_digest(path)
    if not inventory:
        raise RuntimeError("Agent workspace inventory is empty")
    return inventory


def materialize_suite_agent_workspace(
    *,
    repository_root: str | Path,
    task: SuiteTask,
    development_pack_path: str | Path,
    output_dir: str | Path,
) -> AgentWorkspaceManifest:
    """Create a development workspace without any final evaluation cases."""
    repository = Path(repository_root).resolve()
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=False)

    source_pack = load_case_pack(development_pack_path)
    if source_pack.evaluation_set != EvaluationSetName.DEVELOPMENT:
        raise ValueError("Agent workspaces may include only the development set")
    matching = [plan for plan in source_pack.tasks if plan.task_id == task.task_id]
    if len(matching) != 1:
        raise ValueError(
            f"Development pack does not contain exactly one {task.task_id!r}"
        )
    task_pack = CasePack(
        schema_version=source_pack.schema_version,
        protocol_id=source_pack.protocol_id,
        evaluation_set=source_pack.evaluation_set,
        pack_id=f"{source_pack.pack_id}:{task.task_id}",
        tasks=(matching[0],),
    )

    task_destination = output / "task"
    candidate_destination = output / "candidate"
    task_destination.mkdir()
    candidate_destination.mkdir()
    shutil.copy2(task.source_path, task_destination / "task.py")
    shutil.copy2(task.contract_path, task_destination / "input_contract.yaml")
    shutil.copy2(task.generator_path, task_destination / "input_generator.py")
    shutil.copy2(task.source_path, candidate_destination / task.candidate_entry_module)

    package = repository / "src" / "vitakernels"
    shutil.copytree(
        package, output / "src" / "vitakernels",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo", "community", "cli"),
    )
    if task.suite.name == "level2" and task.task_id[:3] in {"045", "048"}:
        vendor = Path("third_party/rfdiffusion_se3_transformer")
        _copy_task(repository / vendor, output / vendor)
    _copy_notices(repository, output)
    shutil.copyfile(
        task.suite.protocol_path,
        output / "evaluation_protocol.yaml",
    )
    write_case_pack(task_pack, output / "development_cases.yaml")
    shutil.copyfile(
        repository / "scripts" / "evaluate_development_workspace.py",
        output / "evaluate_development.py",
    )

    manifest = AgentWorkspaceManifest(
        suite_name=task.suite.name,
        task_format=task.suite.task_format,
        task_id=task.task_id,
        task_path="task",
        candidate_path="candidate",
        candidate_entry_module=task.candidate_entry_module,
        candidate_initialization=(
            "trusted_reference_task_function"
            if task.suite.task_format == "single_python_file"
            else "host_arguments"
        ),
        candidate_directory_is_mutable=True,
        protocol_path="evaluation_protocol.yaml",
        development_pack_path="development_cases.yaml",
        evaluator_path="evaluate_development.py",
        allowed_evaluation_sets=(EvaluationSetName.DEVELOPMENT,),
        final_evaluation_data_included=False,
        file_sha256=_inventory(output, excluded_roots=("candidate",)),
    )
    manifest_path = output / "workspace_manifest.json"
    with manifest_path.open("x", encoding="utf-8") as handle:
        json.dump(
            manifest.model_dump(mode="json"),
            handle,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        handle.write("\n")
    return manifest


def verify_agent_workspace(
    workspace_dir: str | Path,
) -> AgentWorkspaceManifest:
    root = Path(workspace_dir).resolve()
    manifest_path = root / "workspace_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Workspace manifest not found: {manifest_path}")
    with manifest_path.open("r", encoding="utf-8") as handle:
        manifest = AgentWorkspaceManifest.model_validate(json.load(handle))
    if manifest.allowed_evaluation_sets != (EvaluationSetName.DEVELOPMENT,):
        raise ValueError("Agent workspace allows a non-development evaluation set")
    if manifest.final_evaluation_data_included:
        raise ValueError("Agent workspace claims to contain final-evaluation data")
    if not manifest.candidate_directory_is_mutable:
        raise ValueError("Agent workspace candidate directory is not mutable")
    candidate = (root / manifest.candidate_path).resolve()
    if candidate.parent != root or not candidate.is_dir():
        raise ValueError("Agent workspace candidate path is invalid")
    candidate_entry = (candidate / manifest.candidate_entry_module).resolve()
    if candidate not in candidate_entry.parents or not candidate_entry.is_file():
        raise ValueError("Agent workspace candidate entry module is invalid")
    observed_inventory = _inventory(
        root,
        excluded_roots=(manifest.candidate_path,),
    )
    if set(observed_inventory) != set(manifest.file_sha256):
        raise ValueError("Agent workspace immutable file inventory changed")
    for relative, expected_digest in manifest.file_sha256.items():
        path = (root / relative).resolve()
        if root not in path.parents:
            raise ValueError(f"Workspace inventory path escapes root: {relative}")
        if observed_inventory[relative] != expected_digest:
            raise ValueError(f"Workspace file integrity failure: {relative}")
    pack = load_case_pack(root / manifest.development_pack_path)
    if pack.evaluation_set != EvaluationSetName.DEVELOPMENT:
        raise ValueError("Workspace case pack is not the development set")
    if len(pack.tasks) != 1 or pack.tasks[0].task_id != manifest.task_id:
        raise ValueError("Workspace development pack task identity mismatch")
    return manifest
