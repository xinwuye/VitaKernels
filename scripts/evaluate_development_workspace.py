#!/usr/bin/env python3
"""Run development-set correctness checks inside an agent workspace."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


WORKSPACE_ROOT = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(WORKSPACE_ROOT / "src"))
sys.path.insert(1, str(WORKSPACE_ROOT / "third_party/rfdiffusion_se3_transformer"))

from vitakernels.workspace.agent_workspace import verify_agent_workspace  # noqa: E402
from vitakernels.workspace.candidate_artifact import (  # noqa: E402
    validate_level2_candidate_abi,
)
from vitakernels.evaluation.evaluator import (  # noqa: E402
    evaluate_task_candidate,
    render_feedback,
)
from vitakernels.evaluation.io import (  # noqa: E402
    file_digest,
    load_case_pack,
    load_protocol,
    load_task_contract,
)
from vitakernels.inputs.planning import validate_task_case_plan  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entry-point", default="ModelNew")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    manifest_path = WORKSPACE_ROOT / "workspace_manifest.json"
    manifest_digest = file_digest(manifest_path)
    manifest = verify_agent_workspace(WORKSPACE_ROOT)
    candidate_directory = (WORKSPACE_ROOT / manifest.candidate_path).resolve()
    candidate = (candidate_directory / manifest.candidate_entry_module).resolve()
    if candidate_directory not in candidate.parents or not candidate.is_file():
        raise FileNotFoundError(f"Candidate entry module not found: {candidate}")

    contract = load_task_contract(
        WORKSPACE_ROOT / manifest.task_path / "input_contract.yaml"
    )
    if manifest.task_format == "single_python_file":
        validate_level2_candidate_abi(
            WORKSPACE_ROOT / manifest.task_path / "task.py",
            candidate,
            entry_point=args.entry_point,
        )
    protocol = load_protocol(WORKSPACE_ROOT / manifest.protocol_path)
    pack = load_case_pack(WORKSPACE_ROOT / manifest.development_pack_path)
    plan = pack.tasks[0]
    validate_task_case_plan(plan, contract, protocol)
    try:
        report = evaluate_task_candidate(
            task_dir=WORKSPACE_ROOT / manifest.task_path,
            contract=contract,
            plan=plan,
            protocol=protocol,
            candidate_path=candidate,
            candidate_entry_point=args.entry_point,
            device=args.device,
            trusted_initialization_path=(
                WORKSPACE_ROOT / manifest.task_path / contract.model.module
                if manifest.candidate_initialization
                in {
                    "candidate_task_function",
                    "trusted_reference_task_function",
                }
                else None
            ),
            trusted_initialization_function=(
                contract.model.initialization.function
                if manifest.candidate_initialization
                in {
                    "candidate_task_function",
                    "trusted_reference_task_function",
                }
                else None
            ),
        )
    finally:
        if file_digest(manifest_path) != manifest_digest:
            raise RuntimeError("Workspace manifest changed during evaluation")
        verify_agent_workspace(WORKSPACE_ROOT)
    print(
        json.dumps(
            render_feedback(report, protocol),
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
