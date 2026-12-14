#!/usr/bin/env python3
"""Create one suite-specific development workspace without final-evaluation data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from vitakernels.workspace.agent_workspace import materialize_suite_agent_workspace
from vitakernels.evaluation.io import file_digest
from vitakernels.evaluation.suite import (
    discover_suite_contracts,
    get_suite_definition,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", required=True, choices=("level1", "level2"))
    parser.add_argument("--task-id", required=True)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()

    suite = get_suite_definition(args.suite, REPO_ROOT)
    _, tasks = discover_suite_contracts(suite)
    if args.task_id not in tasks:
        parser.error(f"Unknown {suite.name} task ID: {args.task_id}")
    development_pack = suite.benchmark_root / "case_packs" / "development.yaml"
    manifest = materialize_suite_agent_workspace(
        repository_root=REPO_ROOT,
        task=tasks[args.task_id],
        development_pack_path=development_pack,
        output_dir=args.output_dir,
    )
    manifest_path = args.output_dir.resolve() / "workspace_manifest.json"
    print(
        json.dumps(
            {
                "suite": manifest.suite_name,
                "task_id": manifest.task_id,
                "workspace": str(args.output_dir.resolve()),
                "workspace_manifest_sha256": file_digest(manifest_path),
                "candidate_directory": str(
                    args.output_dir.resolve() / manifest.candidate_path
                ),
                "candidate_entry_module": manifest.candidate_entry_module,
                "final_evaluation_data_included": False,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
