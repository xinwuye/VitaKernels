"""Check only the distributed sources; no network or evaluation packs required."""

import json
from pathlib import Path
import re

from vitakernels.evaluation.io import file_digest
from vitakernels.evaluation.suite import discover_suite_contracts, get_suite_definition


ROOT = Path(__file__).resolve().parents[1]


def test_notice_inventory():
    inventory = json.loads((ROOT / "LICENSES/manifest.json").read_bytes())
    paths = {entry["path"] for entry in inventory.values()}
    assert len(paths) == len(inventory)
    assert paths == {
        *(path.relative_to(ROOT).as_posix() for path in (ROOT / "LICENSES").glob("*.txt")),
        "third_party/rfdiffusion_se3_transformer/LICENSE",
        "third_party/rfdiffusion_se3_transformer/NOTICE",
    }
    for record in inventory.values():
        path = ROOT / record["path"]
        assert path.resolve() == path
        assert file_digest(path) == record["sha256"]
        assert record["source"].startswith("https://")
    for doc in ("THIRD_PARTY.md", "README.md"):
        for target in re.findall(r"\]\(([^)]+)\)", (ROOT / doc).read_text()):
            if not target.startswith("https://"):
                assert (ROOT / target).exists(), target


def test_task_metadata_and_provenance():
    credits = (ROOT / "THIRD_PARTY.md").read_text()
    for name in ("level1", "level2"):
        suite = get_suite_definition(name, ROOT)
        contracts, tasks = discover_suite_contracts(suite)
        targets = json.loads((suite.benchmark_root / "source_targets.json").read_bytes())
        assert {row["task_id"] for row in targets["records"]} == set(tasks)
        for key, task in tasks.items():
            source = task.source_path.read_text()
            assert not re.search(
                r"\d+(?:\.\d+)?%|^Validation:|^Graph selection:|IO_VARIANT_REVIEW|calls/forward:",
                source, re.MULTILINE,
            ), key
            if name == "level1":
                for group in re.findall(r"source\(s\): (.+)", source):
                    for model in group.split(", "):
                        assert f"`{model}`" in credits, key
            else:
                assert f"`{key.split('/')[0].split('__')[1]}`" in credits, key
            for row in contracts[key].evidence:
                if not row.reference.startswith(("http://", "https://")):
                    assert (ROOT / row.reference).is_file(), key
                for digest in re.findall(r"SHA-256 ([0-9a-f]{64})", row.claim):
                    assert file_digest(task.source_path) == digest, key


def test_optional_sources_still_match_references():
    lock = json.loads((ROOT / "src/vitakernels/community/sources.lock.json").read_bytes())
    assert len(lock["tasks"]) == lock["task_count"]
    for record in lock["tasks"]:
        assert file_digest(ROOT / record["canonical_source"]) == record["canonical_source_sha256"]
