#!/usr/bin/env python3
"""Evaluate a development directory or frozen candidate for either suite."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from vitakernels.community.policy import resolve_reference
from vitakernels.workspace.candidate_artifact import (
    validate_level2_candidate_abi,
    validate_level2_candidate_sources,
)
from vitakernels.workspace.candidate_snapshot import (
    verify_candidate_snapshot,
    verify_candidate_snapshot_unchanged,
)
from vitakernels.evaluation.evaluator import evaluate_task_candidate, render_feedback
from vitakernels.evaluation.integrity import (
    capture_protected_files,
    verify_protected_files_unchanged,
)
from vitakernels.evaluation.io import (
    canonical_digest,
    file_digest,
    load_case_pack,
    load_case_pack_manifest,
    load_protocol,
)
from vitakernels.inputs.planning import validate_case_pack
from vitakernels.evaluation.schema import EvaluationSetName
from vitakernels.evaluation.suite import (
    discover_suite_contracts,
    get_suite_definition,
    install_suite_runtime_import_roots,
    normalized_task_directory,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_json_exclusive(path: Path, payload: dict, mode: int) -> None:
    destination = path.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    os.chmod(destination, mode)


def _resolve_pack_path(root: Path, relative_path: str) -> Path:
    path = (root / relative_path).resolve()
    if path != root and root not in path.parents:
        raise ValueError(f"Case-pack path escapes suite root: {relative_path}")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", required=True, choices=("level1", "level2"))
    parser.add_argument("--task-id", required=True)
    parser.add_argument("--candidate-dir", type=Path)
    parser.add_argument("--candidate-snapshot", type=Path)
    parser.add_argument("--entry-point", default="ModelNew")
    parser.add_argument(
        "--evaluation-set",
        required=True,
        choices=[item.value for item in EvaluationSetName],
    )
    parser.add_argument("--case-pack", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--performance-schedule-seed", type=int)
    parser.add_argument("--reference", choices=("paper", "explicit"), default="paper",
                        help="Timing only: use the paper baseline or explicit PyTorch for all tasks")
    parser.add_argument("--feedback-output", type=Path)
    parser.add_argument("--internal-log", type=Path)
    args = parser.parse_args()

    evaluation_set = EvaluationSetName(args.evaluation_set)
    if evaluation_set == EvaluationSetName.DEVELOPMENT:
        if args.candidate_dir is None or args.candidate_snapshot is not None:
            parser.error("development requires --candidate-dir only")
    elif args.candidate_snapshot is None or args.candidate_dir is not None:
        parser.error("final_evaluation requires --candidate-snapshot only")

    suite = get_suite_definition(args.suite, REPO_ROOT)
    install_suite_runtime_import_roots(suite)
    protocol = load_protocol(suite.protocol_path)
    contracts, tasks = discover_suite_contracts(suite)
    if args.task_id not in contracts:
        parser.error(f"Unknown {suite.name} task ID: {args.task_id}")
    contract = contracts[args.task_id]
    task = tasks[args.task_id]
    reference = resolve_reference(task, args.reference)

    manifest = load_case_pack_manifest(suite.case_pack_manifest_path)
    commitment = {item.evaluation_set: item for item in manifest.packs}[evaluation_set]
    pack_path = (
        args.case_pack.resolve()
        if args.case_pack is not None
        else _resolve_pack_path(suite.benchmark_root, commitment.artifact_path)
    )
    if file_digest(pack_path) != commitment.file_sha256:
        raise ValueError("Case-pack file does not match its SHA-256 commitment")
    pack = load_case_pack(pack_path)
    if canonical_digest(pack) != commitment.canonical_sha256:
        raise ValueError("Case pack does not match its canonical SHA-256 commitment")
    if pack.evaluation_set != evaluation_set or pack.pack_id != commitment.pack_id:
        raise ValueError("Case-pack identity does not match the requested evaluation set")
    validate_case_pack(pack, contracts, protocol)

    snapshot_digest: str | None = None
    snapshot_manifest_digest: str | None = None
    if evaluation_set == EvaluationSetName.FINAL_EVALUATION:
        snapshot, candidate_directory, snapshot_manifest_digest = (
            verify_candidate_snapshot(args.candidate_snapshot)
        )
        if snapshot.task_id != args.task_id:
            raise ValueError("Candidate snapshot task does not match requested task")
        if snapshot.entry_point != args.entry_point:
            raise ValueError("Candidate snapshot entry point does not match request")
        if snapshot.entry_module != task.candidate_entry_module:
            raise ValueError("Candidate snapshot entry module violates suite contract")
        snapshot_digest = snapshot.artifact_tree_sha256
    else:
        candidate_directory = args.candidate_dir.resolve()
        if not candidate_directory.is_dir():
            raise FileNotFoundError(f"Candidate directory not found: {candidate_directory}")
    candidate_path = (candidate_directory / task.candidate_entry_module).resolve()
    if candidate_directory not in candidate_path.parents or not candidate_path.is_file():
        raise FileNotFoundError(f"Candidate entry module not found: {candidate_path}")
    if suite.task_format == "single_python_file":
        validate_level2_candidate_sources(
            candidate_directory,
            entry_module=task.candidate_entry_module,
        )
        validate_level2_candidate_abi(
            task.source_path,
            candidate_path,
            entry_point=args.entry_point,
        )

    plan = next(item for item in pack.tasks if item.task_id == args.task_id)
    protected_paths = {
        "case_pack": pack_path,
        "case_pack_manifest": suite.case_pack_manifest_path,
        "evaluation_entrypoint": Path(__file__),
        "evaluation_harness": REPO_ROOT / "src" / "vitakernels",
        "evaluation_protocol": suite.protocol_path,
        "reference_source": task.source_path,
        "reference_contract": task.contract_path,
        "reference_generator": task.generator_path,
    }
    protected_commitment = capture_protected_files(protected_paths)
    try:
        with normalized_task_directory(task) as normalized_task:
            report = evaluate_task_candidate(
                worker_diagnostics_root=(
                    args.internal_log.parent / "worker_diagnostics"
                    if args.internal_log is not None
                    else None
                ),
                task_dir=normalized_task,
                contract=contract,
                plan=plan,
                protocol=protocol,
                candidate_path=candidate_path,
                candidate_entry_point=args.entry_point,
                device=args.device,
                performance_schedule_seed=args.performance_schedule_seed,
                timing_model_type=(
                    reference.model_type() if evaluation_set == EvaluationSetName.FINAL_EVALUATION
                    else None
                ),
                trusted_initialization_path=(
                    Path(normalized_task) / contract.model.module
                    if suite.task_format == "single_python_file"
                    and contract.model.initialization.provider == "task_function"
                    else None
                ),
                trusted_initialization_function=(
                    contract.model.initialization.function
                    if suite.task_format == "single_python_file"
                    and contract.model.initialization.provider == "task_function"
                    else None
                ),
            )
    finally:
        try:
            if evaluation_set == EvaluationSetName.FINAL_EVALUATION:
                verify_candidate_snapshot_unchanged(
                    args.candidate_snapshot,
                    expected_tree_sha256=snapshot_digest,
                    expected_manifest_sha256=snapshot_manifest_digest,
                )
        finally:
            verify_protected_files_unchanged(protected_paths, protected_commitment)

    report["suite"] = suite.name
    report["timing_reference"] = reference.metadata() if report["performance_case_count"] else None
    report["pack_id"] = pack.pack_id
    if snapshot_digest is not None:
        report["candidate_snapshot_tree_sha256"] = snapshot_digest
    if args.internal_log is not None:
        _write_json_exclusive(args.internal_log, report, 0o644)
    feedback = render_feedback(report, protocol)
    if report["timing_reference"] is not None:
        feedback["timing_reference"] = report["timing_reference"]
    if args.feedback_output is not None:
        _write_json_exclusive(args.feedback_output, feedback, 0o644)
    else:
        print(json.dumps(feedback, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
