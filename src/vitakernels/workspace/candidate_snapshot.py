"""Integrity-committed task-directory snapshots for final evaluation."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path

from pydantic import Field

from vitakernels.evaluation.io import file_digest
from vitakernels.evaluation.schema import NonEmptyStr, StrictModel


class CandidateSnapshotManifest(StrictModel):
    schema_version: int = Field(default=2, ge=2, le=2)
    task_id: NonEmptyStr
    entry_point: NonEmptyStr
    artifact_path: NonEmptyStr
    entry_module: NonEmptyStr
    artifact_tree_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    artifact_file_count: int = Field(gt=0)
    artifact_size_bytes: int = Field(gt=0)
    file_sha256: dict[NonEmptyStr, str]


def _resolve_entry_module(directory: Path, relative: str) -> Path:
    entry = (directory / relative).resolve()
    if directory not in entry.parents:
        raise ValueError("Candidate entry module escapes the task directory")
    if entry.suffix != ".py" or not entry.is_file():
        raise FileNotFoundError(f"Candidate entry module not found: {entry}")
    return entry


def _inventory(directory: Path) -> tuple[dict[str, str], int]:
    inventory: dict[str, str] = {}
    size_bytes = 0
    for path in sorted(directory.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Candidate snapshots forbid symbolic links: {path}")
        if path.is_dir():
            continue
        if not path.is_file():
            raise ValueError(f"Unsupported candidate artifact: {path}")
        relative = path.relative_to(directory).as_posix()
        inventory[relative] = file_digest(path)
        size_bytes += path.stat().st_size
    if not inventory:
        raise ValueError("Candidate task directory cannot be empty")
    return inventory, size_bytes


def _tree_digest(inventory: dict[str, str]) -> str:
    payload = json.dumps(
        inventory,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def _make_read_only(directory: Path) -> None:
    for path in sorted(directory.rglob("*"), reverse=True):
        os.chmod(path, 0o555 if path.is_dir() else 0o444)
    os.chmod(directory, 0o555)


def create_candidate_snapshot(
    candidate_directory: str | Path,
    snapshot_dir: str | Path,
    *,
    task_id: str,
    entry_point: str,
    entry_module: str,
) -> CandidateSnapshotManifest:
    source = Path(candidate_directory).resolve()
    if not source.is_dir():
        raise FileNotFoundError(f"Candidate task directory not found: {source}")
    _resolve_entry_module(source, entry_module)
    source_inventory_before, _ = _inventory(source)

    destination = Path(snapshot_dir).resolve()
    destination.mkdir(parents=True, exist_ok=False)
    artifact = destination / "candidate"
    manifest_path = destination / "manifest.json"
    shutil.copytree(source, artifact)

    source_inventory_after, _ = _inventory(source)
    if source_inventory_before != source_inventory_after:
        raise RuntimeError("Candidate task directory changed while being snapshotted")
    artifact_inventory, artifact_size = _inventory(artifact)
    if artifact_inventory != source_inventory_before:
        raise RuntimeError("Candidate task-directory snapshot is not byte-identical")
    _resolve_entry_module(artifact, entry_module)

    manifest = CandidateSnapshotManifest(
        task_id=task_id,
        entry_point=entry_point,
        artifact_path=artifact.name,
        entry_module=entry_module,
        artifact_tree_sha256=_tree_digest(artifact_inventory),
        artifact_file_count=len(artifact_inventory),
        artifact_size_bytes=artifact_size,
        file_sha256=artifact_inventory,
    )
    with manifest_path.open("x", encoding="utf-8") as handle:
        json.dump(
            manifest.model_dump(mode="json"),
            handle,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        handle.write("\n")
    _make_read_only(artifact)
    os.chmod(manifest_path, 0o444)
    return manifest


def verify_candidate_snapshot(
    snapshot_dir: str | Path,
) -> tuple[CandidateSnapshotManifest, Path, str]:
    directory = Path(snapshot_dir).resolve()
    manifest_path = directory / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Candidate snapshot manifest not found: {manifest_path}"
        )
    with manifest_path.open("r", encoding="utf-8") as handle:
        manifest = CandidateSnapshotManifest.model_validate(json.load(handle))
    artifact = (directory / manifest.artifact_path).resolve()
    if artifact.parent != directory:
        raise ValueError("Candidate snapshot artifact path escapes its directory")
    if not artifact.is_dir():
        raise FileNotFoundError(
            f"Candidate snapshot task directory not found: {artifact}"
        )
    _resolve_entry_module(artifact, manifest.entry_module)
    inventory, size_bytes = _inventory(artifact)
    if inventory != manifest.file_sha256:
        raise ValueError("Candidate snapshot file inventory does not match manifest")
    if len(inventory) != manifest.artifact_file_count:
        raise ValueError("Candidate snapshot file count does not match manifest")
    if size_bytes != manifest.artifact_size_bytes:
        raise ValueError("Candidate snapshot byte size does not match manifest")
    if _tree_digest(inventory) != manifest.artifact_tree_sha256:
        raise ValueError("Candidate snapshot tree SHA-256 does not match manifest")
    return manifest, artifact, file_digest(manifest_path)


def verify_candidate_snapshot_unchanged(
    snapshot_dir: str | Path,
    *,
    expected_tree_sha256: str,
    expected_manifest_sha256: str,
) -> None:
    manifest, _, manifest_digest = verify_candidate_snapshot(snapshot_dir)
    if manifest.artifact_tree_sha256 != expected_tree_sha256:
        raise RuntimeError("Candidate task directory changed during final evaluation")
    if manifest_digest != expected_manifest_sha256:
        raise RuntimeError(
            "Candidate snapshot manifest changed during final evaluation"
        )
