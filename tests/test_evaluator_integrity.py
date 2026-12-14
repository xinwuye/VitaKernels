from pathlib import Path

import pytest

from vitakernels.evaluation.integrity import (
    capture_protected_files,
    verify_protected_files_unchanged,
)


def test_protected_file_commitment_accepts_unchanged_tree(tmp_path: Path) -> None:
    protected = tmp_path / "protected"
    protected.mkdir()
    (protected / "evaluator.py").write_text("VALUE = 1\n", encoding="utf-8")
    commitment = capture_protected_files({"harness": protected})

    verify_protected_files_unchanged({"harness": protected}, commitment)


def test_protected_file_commitment_rejects_mutation(tmp_path: Path) -> None:
    protected = tmp_path / "protected"
    protected.mkdir()
    evaluator = protected / "evaluator.py"
    evaluator.write_text("VALUE = 1\n", encoding="utf-8")
    commitment = capture_protected_files({"harness": protected})
    evaluator.write_text("VALUE = 2\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="modified=.*evaluator.py"):
        verify_protected_files_unchanged({"harness": protected}, commitment)
