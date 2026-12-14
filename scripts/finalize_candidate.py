#!/usr/bin/env python3
"""Freeze a suite candidate directory into a source-committed snapshot."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from vitakernels.workspace.agent_workspace import verify_agent_workspace
from vitakernels.workspace.candidate_artifact import (
    validate_level2_candidate_abi,
    validate_level2_candidate_sources,
)
from vitakernels.workspace.candidate_snapshot import create_candidate_snapshot
from vitakernels.evaluation.io import file_digest
from vitakernels.evaluation.suite import discover_suite_contracts, get_suite_definition


REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", required=True, choices=("level1", "level2"))
    parser.add_argument("--task-id", required=True)
    parser.add_argument("--entry-point", default="ModelNew")
    parser.add_argument("--workspace", required=True, type=Path)
    parser.add_argument("--workspace-manifest-sha256", required=True)
    parser.add_argument("--snapshot-dir", required=True, type=Path)
    args = parser.parse_args()

    suite = get_suite_definition(args.suite, REPO_ROOT)
    contracts, _ = discover_suite_contracts(suite)
    if args.task_id not in contracts:
        parser.error(f"Unknown {suite.name} task ID: {args.task_id}")
    workspace = args.workspace.resolve()
    workspace_manifest_path = workspace / "workspace_manifest.json"
    if file_digest(workspace_manifest_path) != args.workspace_manifest_sha256:
        raise ValueError("Workspace manifest SHA-256 does not match host commitment")
    workspace_manifest = verify_agent_workspace(workspace)
    if workspace_manifest.suite_name != suite.name:
        raise ValueError("Workspace suite does not match requested suite")
    if workspace_manifest.task_id != args.task_id:
        raise ValueError("Workspace task does not match candidate task")
    candidate = (workspace / workspace_manifest.candidate_path).resolve()
    if candidate.parent != workspace or not candidate.is_dir():
        raise ValueError("Finalized candidate directory is invalid")
    if suite.task_format == "single_python_file":
        validate_level2_candidate_sources(
            candidate,
            entry_module=workspace_manifest.candidate_entry_module,
        )
        validate_level2_candidate_abi(
            workspace / workspace_manifest.task_path / "task.py",
            candidate / workspace_manifest.candidate_entry_module,
            entry_point=args.entry_point,
        )
    snapshot_dir = args.snapshot_dir.resolve()
    if snapshot_dir == workspace or workspace in snapshot_dir.parents:
        raise ValueError("Candidate snapshot must be outside the agent workspace")
    manifest = create_candidate_snapshot(
        candidate,
        snapshot_dir,
        task_id=args.task_id,
        entry_point=args.entry_point,
        entry_module=workspace_manifest.candidate_entry_module,
    )
    print(json.dumps(manifest.model_dump(mode="json"), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
