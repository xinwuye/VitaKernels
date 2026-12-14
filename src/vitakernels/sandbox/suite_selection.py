"""Explicit suite selection for the shared native Agent runners."""

from __future__ import annotations

import os
from pathlib import Path


SUITE_ENV = "VITAKERNELS_SUITE"
EXPECTED_TASK_COUNTS = {"level1": 36, "level2": 72}


def active_suite() -> str:
    suite = os.environ.get(SUITE_ENV, "level2")
    if suite not in EXPECTED_TASK_COUNTS:
        raise ValueError(f"Unsupported Agent campaign suite: {suite!r}")
    return suite


def source_root(repository_root: str | Path) -> Path:
    return (Path(repository_root) / "tasks" / active_suite()).resolve()


def benchmark_root(repository_root: str | Path) -> Path:
    return Path(repository_root) / "protocols" / active_suite()
