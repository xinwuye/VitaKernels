"""Release checkout tests. No agent artifacts or cluster credentials required."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from vitakernels.sandbox.isolation import build_public_repository, WORKER_FILES
from vitakernels.workspace.agent_workspace import materialize_suite_agent_workspace, verify_agent_workspace
from vitakernels.workspace.candidate_snapshot import verify_candidate_snapshot
from vitakernels.evaluation.io import file_digest, load_case_pack, load_protocol
from vitakernels.inputs.planning import validate_case_pack
from vitakernels.evaluation.suite import discover_suite_contracts, get_suite_definition

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("level,count,families", [("level1", 36, 33), ("level2", 72, 53)])
def test_suite(level, count, families, tmp_path):
    suite = get_suite_definition(level, ROOT)
    contracts, tasks = discover_suite_contracts(suite)
    assert len(tasks) == count
    assert len({name.split("_")[0] for name in tasks}) == families
    development = suite.benchmark_root / "case_packs/development.yaml"
    pack = load_case_pack(development)
    validate_case_pack(pack, contracts, load_protocol(suite.protocol_path))
    assert all(len(plan.cases) == 5 for plan in pack.tasks)
    workspace = tmp_path / "workspace"
    manifest = materialize_suite_agent_workspace(
        repository_root=ROOT, task=next(iter(tasks.values())),
        development_pack_path=development, output_dir=workspace,
    )
    assert verify_agent_workspace(workspace) == manifest
    assert not manifest.final_evaluation_data_included
    assert not list(workspace.rglob("final_evaluation.yaml"))
    assert set(WORKER_FILES) <= set(manifest.file_sha256)
    if (ROOT / "THIRD_PARTY.md").is_file():
        assert "THIRD_PARTY.md" in manifest.file_sha256
        for entry in json.loads((workspace / "LICENSES/manifest.json").read_bytes()).values():
            assert manifest.file_sha256[entry["path"]] == entry["sha256"]
    (workspace / "src/vitakernels/sandbox/isolation.py").write_text("changed")
    with pytest.raises(ValueError, match="integrity"):
        verify_agent_workspace(workspace)


def test_worker_only_runtime(tmp_path):
    root = tmp_path / "worker"
    files = {item["path"] for item in build_public_repository(ROOT, root)["files"]}
    assert {path for path in files if path.startswith("src/vitakernels/sandbox/")} == set(WORKER_FILES)
    assert not any("case_packs" in path or "campaign" in path for path in files)
    assert not any("/community/" in path or "/cli/" in path for path in files)
    assert all((root / path).stat().st_mode & 0o222 == 0 for path in files)


def test_standalone_development_and_freeze(tmp_path):
    # Use only the unmodified reference as a disposable, trusted CPU fixture.
    workspace = tmp_path / "work"
    command = [sys.executable, str(ROOT / "scripts" / "vk.py")]
    task = ["--suite", "level1", "--task-id", "007_Exp"]
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTHONPATH", "VITAKERNELS_"))}
    def run(*args):
        return json.loads(subprocess.check_output(args, cwd=tmp_path, env=env, text=True))

    info = run(*command, "workspace", *task, "--output-dir", workspace)
    digest = info["workspace_manifest_sha256"]
    assert digest == file_digest(workspace / "workspace_manifest.json")
    entry = workspace / "candidate/candidate.py"
    with entry.open("a") as stream:
        stream.write("\nclass ModelNew(Model):\n    pass\n")
    feedback = run(sys.executable, workspace / "evaluate_development.py", "--device", "cpu")
    assert feedback["passed"] and feedback["passed_case_count"] == 5
    snapshot = tmp_path / "snapshot"
    run(*command, "freeze", *task, "--workspace", workspace,
        "--workspace-manifest-sha256", digest, "--snapshot-dir", snapshot)
    assert verify_candidate_snapshot(snapshot)[0].task_id == "007_Exp"
