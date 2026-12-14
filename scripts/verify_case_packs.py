#!/usr/bin/env python3
"""Verify published case packs, commitments, coverage, and disjointness."""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

from vitakernels.evaluation.io import (
    canonical_digest,
    file_digest,
    load_case_pack,
    load_case_pack_manifest,
    load_protocol,
)
from vitakernels.inputs.planning import assert_case_packs_disjoint, validate_case_pack
from vitakernels.evaluation.schema import (
    CasePack,
    CasePackCommitment,
    CasePurpose,
    EvaluationSetName,
)
from vitakernels.evaluation.suite import discover_suite_contracts, get_suite_definition


REPO_ROOT = Path(__file__).resolve().parents[1]


def _resolve_published_path(root: Path, relative_path: str) -> Path:
    path = (root / relative_path).resolve()
    if path != root and root not in path.parents:
        raise ValueError(f"Published case-pack path escapes suite root: {relative_path}")
    return path


def _verify_pack(
    path: Path,
    commitment: CasePackCommitment,
    contracts: dict,
    protocol: object,
) -> CasePack:
    pack = load_case_pack(path)
    if pack.evaluation_set != commitment.evaluation_set:
        raise ValueError(f"Evaluation-set commitment mismatch: {path}")
    if pack.pack_id != commitment.pack_id:
        raise ValueError(f"Pack-ID commitment mismatch: {path}")
    if file_digest(path) != commitment.file_sha256:
        raise ValueError(f"File SHA-256 commitment mismatch: {path}")
    if canonical_digest(pack) != commitment.canonical_sha256:
        raise ValueError(f"Canonical SHA-256 commitment mismatch: {path}")
    if len(pack.tasks) != commitment.task_count:
        raise ValueError(f"Task-count commitment mismatch: {path}")
    total_cases = sum(len(task.cases) for task in pack.tasks)
    if total_cases != commitment.total_case_count:
        raise ValueError(f"Total-case commitment mismatch: {path}")
    for task in pack.tasks:
        correctness = sum(case.purpose == CasePurpose.CORRECTNESS for case in task.cases)
        performance = sum(case.purpose == CasePurpose.PERFORMANCE for case in task.cases)
        if (
            correctness != commitment.correctness_case_count_per_task
            or performance != commitment.performance_case_count_per_task
        ):
            raise ValueError(f"Per-task purpose counts mismatch: {path}/{task.task_id}")
    validate_case_pack(pack, contracts, protocol)
    return pack


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", required=True, choices=("level1", "level2"))
    args = parser.parse_args()
    suite = get_suite_definition(args.suite, REPO_ROOT)
    protocol = load_protocol(suite.protocol_path)
    contracts, _ = discover_suite_contracts(suite)
    manifest = load_case_pack_manifest(suite.case_pack_manifest_path)
    if manifest.protocol_id != protocol.protocol_id:
        raise ValueError("Manifest protocol does not match evaluation protocol")
    if manifest.task_count != len(contracts):
        raise ValueError("Manifest task count does not match discovered contracts")

    commitments = {item.evaluation_set: item for item in manifest.packs}
    packs: dict[EvaluationSetName, CasePack] = {}
    for evaluation_set in EvaluationSetName:
        commitment = commitments[evaluation_set]
        policy = getattr(protocol.evaluation_sets, evaluation_set.value)
        if (
            commitment.correctness_case_count_per_task != policy.correctness_case_count
            or commitment.performance_case_count_per_task != policy.performance_case_count
        ):
            raise ValueError(f"Manifest case counts disagree for {evaluation_set.value}")
        packs[evaluation_set] = _verify_pack(
            _resolve_published_path(suite.benchmark_root, commitment.artifact_path),
            commitment,
            contracts,
            protocol,
        )
    for first, second in itertools.combinations(packs.values(), 2):
        assert_case_packs_disjoint(first, second)
    total = sum(len(task.cases) for pack in packs.values() for task in pack.tasks)
    print(
        f"Verified {suite.name}: {len(contracts)} tasks and {total} cases; "
        "development and final-evaluation packs are disjoint."
    )


if __name__ == "__main__":
    main()
