from __future__ import annotations

from types import SimpleNamespace

import torch

from vitakernels.inputs.level2 import (
    _build_value,
    _tensor_from_recipe,
    _validate_rule,
    plan_case,
)
from vitakernels.evaluation.schema import (
    CasePurpose,
    ControlCategory,
    ControlStatus,
    EvaluationSetName,
    OutputLeafSpec,
    OutputSpec,
    OutputStructure,
)
from vitakernels.inputs.shapes import validate_output_shapes


def _generator() -> torch.Generator:
    return torch.Generator(device="cpu").manual_seed(7301)


def test_level2_random_rotation_recipe_generates_so3() -> None:
    value = _tensor_from_recipe(
        {
            "shape": [4, 3, 3],
            "dtype": "float32",
            "distribution": "random_rotation",
        },
        {},
        generator=_generator(),
        device=torch.device("cpu"),
    )
    _validate_rule(
        {"kind": "orthonormal_rotation", "path": "args[0]"},
        inputs=(value,),
        dimensions={},
    )


def test_level2_low_precision_laplace_sampling_is_finite_and_reproducible() -> None:
    recipe = {
        "shape": [4096],
        "dtype": "bfloat16",
        "distribution": "activation",
    }
    dimensions = {"input_distribution": "laplace", "input_scale": 2.0}
    first = _tensor_from_recipe(
        recipe,
        dimensions,
        generator=_generator(),
        device=torch.device("cpu"),
    )
    second = _tensor_from_recipe(
        recipe,
        dimensions,
        generator=_generator(),
        device=torch.device("cpu"),
    )

    assert first.dtype == torch.bfloat16
    assert bool(torch.isfinite(first).all())
    assert torch.equal(first, second)


def test_level2_simplex_and_categorical_column_recipes() -> None:
    simplex = _tensor_from_recipe(
        {"shape": [5, 7], "dtype": "float32", "distribution": "simplex"},
        {},
        generator=_generator(),
        device=torch.device("cpu"),
    )
    categories = _tensor_from_recipe(
        {
            "shape": [11, 2],
            "dtype": "int64",
            "distribution": "categorical_columns",
            "highs": [6, 3],
        },
        {},
        generator=_generator(),
        device=torch.device("cpu"),
    )
    _validate_rule(
        {"kind": "simplex", "path": "args[0]"},
        inputs=(simplex,),
        dimensions={},
    )
    _validate_rule(
        {
            "kind": "categorical_columns",
            "path": "args[1]",
            "highs": [6, 3],
        },
        inputs=(simplex, categories),
        dimensions={},
    )


def test_level2_argument_reference_preserves_values_without_storage_aliasing() -> None:
    source = torch.randn(3, 5)
    copied = _build_value(
        {"kind": "argument_ref", "index": 0},
        {},
        generator=_generator(),
        device=torch.device("cpu"),
        built_arguments=[source],
    )
    assert torch.equal(source, copied)
    assert source.data_ptr() != copied.data_ptr()


def test_scalar_none_output_leaf_is_shape_validated() -> None:
    output = (torch.ones(2, 3), None)
    spec = OutputSpec(
        structure=OutputStructure.TUPLE,
        leaves=(
            OutputLeafSpec(
                path="$[0]",
                dtype="float32",
                shape=("batch_size", 3),
                semantics="Tensor output.",
            ),
            OutputLeafSpec(
                path="$[1]",
                kind="scalar",
                dtype="none",
                shape=(),
                semantics="Source forward returns no recurrent state.",
            ),
        ),
    )
    validate_output_shapes(
        [("$[0]", output[0]), ("$[1]", output[1])],
        spec,
        {"batch_size": 2},
    )


def test_level2_planner_correlates_structural_roles_and_rotates_values() -> None:
    def control(name: str, category: ControlCategory, choices: tuple[object, ...]):
        return SimpleNamespace(
            name=name,
            category=category,
            status=ControlStatus.VARIABLE,
            domain=SimpleNamespace(choices=choices),
        )

    contract = SimpleNamespace(
        controls=(
            control("batch_size", ControlCategory.BATCH, (1, 2)),
            control("sequence_length", ControlCategory.SHAPE, (16, 32, 64)),
            control(
                "input_distribution",
                ControlCategory.DISTRIBUTION,
                ("normal", "uniform", "laplace"),
            ),
            control(
                "graph_topology",
                ControlCategory.GRAPH_TOPOLOGY,
                ("chain", "cycle", "complete"),
            ),
        ),
        generator=SimpleNamespace(
            settings={
                "performance_roles": ["small", "nominal", "stress"],
                "size_role_lock": [
                    "batch_size",
                    "sequence_length",
                    "graph_topology",
                ],
                "control_role_values": {
                    "batch_size": [1, 1, 2],
                    "sequence_length": [16, 32, 64],
                    "input_distribution": ["normal", "uniform", "laplace"],
                    "graph_topology": ["chain", "cycle", "complete"],
                },
            }
        ),
    )

    correctness = [
        plan_case(
            index=index,
            evaluation_set=EvaluationSetName.FINAL_EVALUATION,
            purpose=CasePurpose.CORRECTNESS,
            planner_seed=1000 + index,
            contract=contract,
        )
        for index in range(3)
    ]
    assert [case["parameters"]["batch_size"] for case in correctness] == [1, 1, 2]
    assert [
        case["parameters"]["sequence_length"] for case in correctness
    ] == [16, 32, 64]
    assert {
        case["parameters"]["input_distribution"] for case in correctness
    } == {"normal", "uniform", "laplace"}
    assert [
        case["parameters"]["graph_topology"] for case in correctness
    ] == ["chain", "cycle", "complete"]

    performance = plan_case(
        index=2,
        evaluation_set=EvaluationSetName.FINAL_EVALUATION,
        purpose=CasePurpose.PERFORMANCE,
        planner_seed=2000,
        contract=contract,
    )
    assert performance["role"] == "stress"
    assert performance["parameters"] == {
        "batch_size": 2,
        "sequence_length": 64,
        "input_distribution": "laplace",
        "graph_topology": "complete",
    }
