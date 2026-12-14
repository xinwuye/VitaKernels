"""Runtime integrity commitments for host-owned evaluation files."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from vitakernels.evaluation.io import file_digest


_IGNORED_SUFFIXES = {".pyc", ".pyo"}


@dataclass(frozen=True)
class ProtectedFileCommitment:
    """Byte-level inventory captured before untrusted candidate execution."""

    file_sha256: dict[str, str]


def _inventory(paths: Mapping[str, str | Path]) -> dict[str, str]:
    inventory: dict[str, str] = {}
    for label, raw_path in sorted(paths.items()):
        path = Path(raw_path).resolve()
        if not path.exists():
            raise FileNotFoundError(f"Protected path not found: {path}")
        candidates = [path] if path.is_file() else sorted(path.rglob("*"))
        for candidate in candidates:
            if candidate.is_symlink():
                raise ValueError(f"Protected paths forbid symbolic links: {candidate}")
            if candidate.is_dir():
                continue
            if not candidate.is_file():
                raise ValueError(f"Unsupported protected path entry: {candidate}")
            if "__pycache__" in candidate.parts or candidate.suffix in _IGNORED_SUFFIXES:
                continue
            relative = candidate.name if path.is_file() else candidate.relative_to(path)
            key = f"{label}/{Path(relative).as_posix()}"
            if key in inventory:
                raise ValueError(f"Duplicate protected-file inventory key: {key}")
            inventory[key] = file_digest(candidate)
    if not inventory:
        raise ValueError("Protected-file inventory cannot be empty")
    return inventory


def capture_protected_files(
    paths: Mapping[str, str | Path],
) -> ProtectedFileCommitment:
    return ProtectedFileCommitment(file_sha256=_inventory(paths))


def verify_protected_files_unchanged(
    paths: Mapping[str, str | Path],
    commitment: ProtectedFileCommitment,
) -> None:
    observed = _inventory(paths)
    if observed != commitment.file_sha256:
        expected_names = set(commitment.file_sha256)
        observed_names = set(observed)
        added = sorted(observed_names - expected_names)
        removed = sorted(expected_names - observed_names)
        modified = sorted(
            name
            for name in expected_names & observed_names
            if observed[name] != commitment.file_sha256[name]
        )
        raise RuntimeError(
            "Host-owned evaluation files changed during candidate execution: "
            f"added={added}, removed={removed}, modified={modified}"
        )
