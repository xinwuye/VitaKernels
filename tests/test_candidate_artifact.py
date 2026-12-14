from __future__ import annotations

from pathlib import Path

import pytest

from vitakernels.workspace.candidate_artifact import validate_level2_candidate_abi


REFERENCE = """\
class Model:
    pass

def get_init_inputs():
    return [4]

def get_inputs():
    return []
"""


def _write_sources(tmp_path: Path, candidate_source: str) -> tuple[Path, Path]:
    reference = tmp_path / "reference.py"
    candidate = tmp_path / "candidate.py"
    reference.write_text(REFERENCE, encoding="utf-8")
    candidate.write_text(candidate_source, encoding="utf-8")
    return reference, candidate


def test_level2_candidate_abi_accepts_exact_reference_definitions(
    tmp_path: Path,
) -> None:
    reference, candidate = _write_sources(
        tmp_path,
        REFERENCE + "\nclass ModelNew:\n    pass\n",
    )
    validate_level2_candidate_abi(reference, candidate)


def test_level2_candidate_abi_allows_instance_vars_introspection(
    tmp_path: Path,
) -> None:
    reference, candidate = _write_sources(
        tmp_path,
        REFERENCE
        + "\nclass ModelNew:\n"
        + "    def forward(self):\n"
        + "        return vars(self)\n",
    )
    validate_level2_candidate_abi(reference, candidate)


@pytest.mark.parametrize(
    "extra",
    [
        "\nget_init_inputs = lambda: [8]\n",
        "\nfrom helper import value as get_inputs\n",
        "\nif True:\n    Model = object\n",
        "\nexec('Model = object')\n",
    ],
)
def test_level2_candidate_abi_rejects_protected_rebinding(
    tmp_path: Path,
    extra: str,
) -> None:
    reference, candidate = _write_sources(
        tmp_path,
        REFERENCE + "\nclass ModelNew:\n    pass\n" + extra,
    )
    with pytest.raises(ValueError):
        validate_level2_candidate_abi(reference, candidate)


def test_level2_candidate_abi_rejects_changed_helper(tmp_path: Path) -> None:
    candidate_source = REFERENCE.replace("return [4]", "return [8]")
    reference, candidate = _write_sources(
        tmp_path,
        candidate_source + "\nclass ModelNew:\n    pass\n",
    )
    with pytest.raises(ValueError, match="get_init_inputs"):
        validate_level2_candidate_abi(reference, candidate)


def test_level2_candidate_abi_rejects_nested_entry(tmp_path: Path) -> None:
    reference, candidate = _write_sources(
        tmp_path,
        REFERENCE + "\nclass Wrapper:\n    class ModelNew:\n        pass\n",
    )
    with pytest.raises(ValueError, match="static top-level ModelNew"):
        validate_level2_candidate_abi(reference, candidate)
