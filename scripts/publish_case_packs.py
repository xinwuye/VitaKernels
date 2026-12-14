#!/usr/bin/env python3
"""Atomically build and publish both case packs for a declared suite."""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

import yaml

from vitakernels.inputs.builder import build_suite_case_pack
from vitakernels.evaluation.io import canonical_digest, file_digest, write_case_pack
from vitakernels.inputs.planning import assert_case_packs_disjoint
from vitakernels.evaluation.schema import (
    CasePack,
    CasePackCommitment,
    CasePackManifest,
    CasePurpose,
    EvaluationSetName,
)
from vitakernels.evaluation.suite import get_suite_definition


REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_seed_key(path: Path) -> bytes:
    if not path.is_file():
        raise FileNotFoundError(f"Seed-key file not found: {path}")
    value = path.read_bytes()
    if value.endswith(b"\n"):
        value = value[:-1]
    if not value:
        raise ValueError(f"Seed-key file is empty: {path}")
    return value


def _commitment(pack: CasePack, path: Path) -> CasePackCommitment:
    first_plan = pack.tasks[0]
    correctness_count = sum(
        case.purpose == CasePurpose.CORRECTNESS for case in first_plan.cases
    )
    performance_count = sum(
        case.purpose == CasePurpose.PERFORMANCE for case in first_plan.cases
    )
    filename = (
        "development.yaml"
        if pack.evaluation_set == EvaluationSetName.DEVELOPMENT
        else "final_evaluation.yaml"
    )
    return CasePackCommitment(
        evaluation_set=pack.evaluation_set,
        pack_id=pack.pack_id,
        visibility="published",
        artifact_path=f"case_packs/{filename}",
        task_count=len(pack.tasks),
        correctness_case_count_per_task=correctness_count,
        performance_case_count_per_task=performance_count,
        total_case_count=sum(len(plan.cases) for plan in pack.tasks),
        file_sha256=file_digest(path),
        canonical_sha256=canonical_digest(pack),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", required=True, choices=("level1", "level2"))
    parser.add_argument("--development-seed-key-file", required=True, type=Path)
    parser.add_argument("--final-seed-key-file", required=True, type=Path)
    parser.add_argument("--development-pack-id", required=True)
    parser.add_argument("--final-pack-id", required=True)
    args = parser.parse_args()

    development_key = _load_seed_key(args.development_seed_key_file.resolve())
    final_key = _load_seed_key(args.final_seed_key_file.resolve())
    if development_key == final_key:
        raise ValueError("Development and final-evaluation seed keys must differ")

    suite = get_suite_definition(args.suite, REPO_ROOT)
    destination = suite.benchmark_root / "case_packs"
    if destination.exists():
        raise FileExistsError(
            f"Refusing to overwrite a published case-pack directory: {destination}"
        )

    packs = {
        EvaluationSetName.DEVELOPMENT: build_suite_case_pack(
            suite,
            evaluation_set=EvaluationSetName.DEVELOPMENT,
            seed_key=development_key,
            pack_id=args.development_pack_id,
        ),
        EvaluationSetName.FINAL_EVALUATION: build_suite_case_pack(
            suite,
            evaluation_set=EvaluationSetName.FINAL_EVALUATION,
            seed_key=final_key,
            pack_id=args.final_pack_id,
        ),
    }
    assert_case_packs_disjoint(
        packs[EvaluationSetName.DEVELOPMENT],
        packs[EvaluationSetName.FINAL_EVALUATION],
    )

    suite.benchmark_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".case-packs-", dir=suite.benchmark_root
    ) as raw_staging:
        staged = Path(raw_staging) / "case_packs"
        staged.mkdir()
        paths = {
            EvaluationSetName.DEVELOPMENT: staged / "development.yaml",
            EvaluationSetName.FINAL_EVALUATION: staged / "final_evaluation.yaml",
        }
        for evaluation_set, pack in packs.items():
            write_case_pack(pack, paths[evaluation_set])
            os.chmod(paths[evaluation_set], 0o644)

        manifest = CasePackManifest(
            schema_version=2,
            protocol_id=packs[EvaluationSetName.DEVELOPMENT].protocol_id,
            task_count=len(packs[EvaluationSetName.DEVELOPMENT].tasks),
            seed_derivation="hmac-sha256",
            commitment_algorithm="sha256",
            evaluation_sets_disjoint=True,
            packs=tuple(
                _commitment(packs[evaluation_set], paths[evaluation_set])
                for evaluation_set in EvaluationSetName
            ),
        )
        manifest_path = staged / "manifest.yaml"
        with manifest_path.open("x", encoding="utf-8") as handle:
            yaml.safe_dump(
                manifest.model_dump(mode="json"),
                handle,
                sort_keys=False,
                allow_unicode=False,
            )
        os.chmod(manifest_path, 0o644)
        os.replace(staged, destination)

    total_cases = sum(
        len(plan.cases) for pack in packs.values() for plan in pack.tasks
    )
    print(
        f"Published {args.suite}: {len(packs[EvaluationSetName.DEVELOPMENT].tasks)} "
        f"tasks, {total_cases} cases, development/final packs disjoint"
    )


if __name__ == "__main__":
    main()
