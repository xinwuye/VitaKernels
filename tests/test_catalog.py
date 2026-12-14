"""Paper cross-checks, independent of cluster access and upstream downloads."""

from collections import Counter, defaultdict
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from vitakernels.community.catalog import selected_tasks
from vitakernels.community.policy import resolve_reference
from vitakernels.evaluation.evaluator import _timing_model
from vitakernels.evaluation.suite import discover_suite_tasks, get_suite_definition

ROOT = Path(__file__).resolve().parents[1]
ROWS = json.loads((ROOT / "tasks/catalog.json").read_bytes())


def test_paper_catalog():
    table = {(row["suite"], row["task_id"]): row for row in ROWS}
    assert len(table) == len(ROWS) == 108
    covered = set()
    for level in ("level1", "level2"):
        for key, task in discover_suite_tasks(get_suite_definition(level, ROOT)).items():
            row = table[level, key]
            assert ROOT / row["source"] == task.source_path
            choice = resolve_reference(task)
            assert choice.implementation == row["performance_reference"]
            assert resolve_reference(task, "explicit").model_type() is None
            if choice.implementation == "community":
                assert level == "level2"
                covered.add(key)
                assert choice.paper_validation_waiver == (key[:3] in {"017", "020"})
                assert not choice.metadata()["apply_historical_waiver"]
                assert (choice.backend == "upstream_pytorch_fallback") == key.startswith("003_")
            else:
                assert choice.model_type() is None
    assert covered == set(selected_tasks())
    assert len({key[:3] for key in covered}) == 10


def test_motif_matrix():
    rows = [r for r in ROWS if r["suite"] == "level2"]
    assert len({r["parent_model"] for r in rows}) == 32
    assert len({frozenset(r["motifs"]) for r in rows}) == 30
    families = defaultdict(set)
    counts = Counter()
    for row in rows:
        assert row["motifs"]
        counts.update(row["motifs"])
        for motif in row["motifs"]:
            families[motif].add(row["family_id"])
    assert {m: (len(families[m]), n) for m, n in counts.items()} == {
        "Attention": (23, 36), "Feedforward Networks": (28, 30),
        "Normalization": (29, 35), "Graph Message Passing": (15, 22),
        "Geometric Operations": (13, 13), "Tensor Interactions": (11, 12),
        "Convolution": (4, 7), "Pooling": (4, 5), "State Space Recurrence": (1, 1),
    }


def test_unbound_configuration_is_not_a_fallback(tmp_path):
    tasks = discover_suite_tasks(get_suite_definition("level2", ROOT))
    task = tasks[next(iter(selected_tasks()))]
    with pytest.raises(ValueError, match="binding"):
        resolve_reference(replace(task, source_path=tmp_path / "other.py"))
    with pytest.raises(ValueError, match="binding"):
        resolve_reference(replace(task, task_id=task.task_id + "-unbound"))


def test_community_uses_canonical_weights():
    class Native(torch.nn.Linear):
        def load_canonical_state(self, state):
            self.load_state_dict(state, strict=True)

    explicit = torch.nn.Linear(3, 5)
    task = SimpleNamespace(get_init_inputs=lambda: [3, 5])
    assert _timing_model(explicit, task, None, "cpu") is explicit
    reference = _timing_model(explicit, task, Native, "cpu")
    assert not reference.training and reference is not explicit
    assert torch.equal(reference.weight, explicit.weight)
    assert torch.equal(reference.bias, explicit.bias)
