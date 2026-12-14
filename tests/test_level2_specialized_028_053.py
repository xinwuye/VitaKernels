from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch

from vitakernels.inputs.level2_specialized_028_053 import (
    generate_specialized,
    validate_specialized,
)


_REPOSITORY = Path(__file__).resolve().parents[1]
_LEVEL2 = _REPOSITORY / "tasks/level2"
_UNUSED_TASK = _LEVEL2 / "unused.py"


def _generator(seed: int = 1234) -> torch.Generator:
    return torch.Generator(device="cpu").manual_seed(seed)


def _generate(
    kind: str,
    dimensions: dict[str, Any],
    settings: dict[str, Any] | None = None,
    *,
    seed: int = 1234,
    task: Path = _UNUSED_TASK,
) -> list[Any]:
    result = generate_specialized(
        kind,
        task,
        dimensions,
        settings or {},
        _generator(seed),
        torch.device("cpu"),
    )
    assert result is not None
    return result


def _assert_nested_equal(left: Any, right: Any) -> None:
    if torch.is_tensor(left):
        assert torch.is_tensor(right)
        assert torch.equal(left, right)
        assert left.stride() == right.stride()
        return
    assert type(left) is type(right)
    if isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            _assert_nested_equal(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for first, second in zip(left, right, strict=True):
            _assert_nested_equal(first, second)
    else:
        assert left == right


def test_unsupported_generator_kind_is_not_claimed() -> None:
    assert (
        generate_specialized(
            "declarative",
            _UNUSED_TASK,
            {},
            {},
            _generator(),
            torch.device("cpu"),
        )
        is None
    )
    assert validate_specialized("declarative", [], {}, {}) is False


@pytest.mark.parametrize(
    ("variant", "expected_shape", "bias_count"),
    [
        ("msa_row_pair_bias", (5, 16, 256), 2),
        ("msa_column_mask_bias", (16, 5, 256), 1),
    ],
)
def test_openfold_attention_preserves_alias_and_mask_link(
    variant: str, expected_shape: tuple[int, ...], bias_count: int
) -> None:
    dimensions = {
        "msa_depth": 5,
        "residue_count": 16,
        "state_distribution": "uniform",
        "pair_bias_distribution": "laplace",
        "mask_pattern": "interior_holes",
        "lma_q_chunk": 1024,
        "lma_kv_chunk": 4096,
    }
    settings = {
        "variant": variant,
        "alias_q_x_kv_x": True,
        "additive_mask_value": -1.0e9,
    }
    first = _generate("openfold_attention", dimensions, settings)
    second = _generate("openfold_attention", dimensions, settings)
    assert first[0].shape == expected_shape
    assert first[0] is first[1]
    assert len(first[2]) == bias_count
    _assert_nested_equal(first, second)
    assert validate_specialized("openfold_attention", first, dimensions, settings)

    corrupted = list(first)
    corrupted[2] = [item.clone() for item in first[2]]
    corrupted[2][0].zero_()
    with pytest.raises(ValueError, match="derived from flash_mask"):
        validate_specialized("openfold_attention", corrupted, dimensions, settings)


def test_mace_zbl_links_species_edges_and_positive_distances() -> None:
    dimensions = {
        "node_count": 4,
        "edge_count": 12,
        "graph_topology": "offset_cycle",
        "element_assignment": "seeded_balanced",
        "distance_regime": "near_cutoff",
    }
    values = _generate("mace_zbl", dimensions)
    assert validate_specialized("mace_zbl", values, dimensions, {})
    assert torch.equal(values[1].sum(dim=-1), torch.ones(4, dtype=torch.float64))
    assert bool((values[0] > 0).all())
    assert not bool((values[2][0] == values[2][1]).any())


def test_pocket2mol_attention_edges_links_every_triangle_field() -> None:
    dimensions = {
        "compose_node_count": 10,
        "edge_count": 12,
        "attention_pair_count": 48,
        "edge_feature_distribution": "laplace",
        "coordinate_scale_angstrom": 1.0,
    }
    settings = {"triangle_types": {"categories": [-1, 0, 1, 2, 3]}}
    values = _generate("pocket2mol_attention_edges", dimensions, settings)
    assert values[0][1].stride() == (96, 1, 32)
    assert validate_specialized(
        "pocket2mol_attention_edges", values, dimensions, settings
    )
    corrupted = list(values)
    corrupted[4] = values[4].clone()
    corrupted[4][0, 0] = (corrupted[4][0, 0] + 1) % 10
    with pytest.raises(ValueError, match="derived from attention edge pairs"):
        validate_specialized(
            "pocket2mol_attention_edges", corrupted, dimensions, settings
        )


def test_pocket2mol_message_and_subset_generators() -> None:
    message_dimensions = {
        "node_count": 10,
        "message_count": 30,
        "feature_distribution": "uniform",
        "distance_domain": "mixed_beyond_cutoff",
    }
    message_settings = {"distance": {"cutoff": 10.0}}
    messages = _generate(
        "pocket2mol_message", message_dimensions, message_settings
    )
    assert messages[1][1].stride() == (192, 1, 64)
    assert bool((messages[3] > 10.0).any())
    assert validate_specialized(
        "pocket2mol_message", messages, message_dimensions, message_settings
    )

    frontier_dimensions = {
        "node_count": 10,
        "ligand_index_count": 6,
        "feature_distribution": "normal",
        "ligand_subset": "seeded_subset",
    }
    frontier = _generate("pocket2mol_frontier", frontier_dimensions)
    assert validate_specialized(
        "pocket2mol_frontier", frontier, frontier_dimensions, {}
    )
    assert frontier[1].unique().numel() == 6

    position_dimensions = {
        "node_count": 10,
        "focal_count": 3,
        "feature_distribution": "normal",
        "coordinate_scale_angstrom": 1.0,
        "focal_subset": "spaced",
    }
    position = _generate("pocket2mol_position", position_dimensions)
    assert validate_specialized(
        "pocket2mol_position", position, position_dimensions, {}
    )
    assert float(torch.pdist(position[2]).min()) >= 0.1


def test_proteinmpnn_enc_layer_recomputes_neighbor_attention_mask() -> None:
    dimensions = {
        "batch_size": 1,
        "residue_count": 32,
        "neighbor_count": 32,
        "feature_distribution": "laplace",
        "mask_pattern": "interior_holes",
        "neighbor_topology": "irregular",
    }
    values = _generate("proteinmpnn_enc_layer", dimensions)
    assert validate_specialized(
        "proteinmpnn_enc_layer", values, dimensions, {}
    )
    corrupted = list(values)
    corrupted[4] = values[4].clone()
    corrupted[4][0, 0, 0] = 1.0 - corrupted[4][0, 0, 0]
    with pytest.raises(ValueError, match="not linked"):
        validate_specialized(
            "proteinmpnn_enc_layer", corrupted, dimensions, {}
        )


def test_proteinmpnn_features_preserves_chain_and_geometry_contract() -> None:
    dimensions = {
        "batch_size": 2,
        "residue_count": 32,
        "neighbor_count": 32,
        "backbone_geometry": "multi_chain_rigid_transform",
        "mask_pattern": "right_padding",
        "residue_index": "two_chain_with_gap",
        "chain_labels": "two_chains",
    }
    values = _generate("proteinmpnn_features", dimensions)
    assert validate_specialized("proteinmpnn_features", values, dimensions, {})
    assert bool((values[2][:, 16] - values[2][:, 15] > 1).all())
    assert set(values[3].unique().tolist()) == {0, 1}


def test_rfdiffusion_str2str_links_rigid_state_and_backbone() -> None:
    dimensions = {
        "batch_size": 1,
        "msa_depth": 8,
        "residue_count": 16,
        "representation_distribution": "uniform",
        "backbone_geometry": "rigidly_transformed_backbone",
        "residue_index": "single_gap",
        "motif_mask": "contiguous_segment",
    }
    first = _generate("rfdiffusion_str2str", dimensions)
    second = _generate("rfdiffusion_str2str", dimensions)
    _assert_nested_equal(first, second)
    assert validate_specialized("rfdiffusion_str2str", first, dimensions, {})
    assert torch.allclose(first[4][:, :, 1], first[3])


def test_rhodesign_generators_enforce_geometry_and_masks() -> None:
    dihedral_dimensions = {
        "batch_size": 2,
        "residue_count": 16,
        "rna_geometry": "bounded_perturbation",
        "coordinate_scale_angstrom": 0.5,
    }
    dihedral_settings = {
        "dihedral_subsets": [[0, 1, 2, 3], [2, 1, 0, 4], [0, 4, 5, 6]],
        "minimum_bond_norm": 0.1,
        "minimum_plane_normal_norm": 0.01,
    }
    dihedral = _generate(
        "rhodesign_dihedral", dihedral_dimensions, dihedral_settings
    )
    assert validate_specialized(
        "rhodesign_dihedral",
        dihedral,
        dihedral_dimensions,
        dihedral_settings,
    )

    graph_dimensions = {
        "batch_size": 2,
        "residue_count": 32,
        "flattened_node_count": 64,
        "backbone_geometry": "multi_graph_rigid_transform",
        "coordinate_mask": "scattered_missing",
        "padding_mask": "mixed_batch_lengths",
        "confidence": "mixed_confidence",
    }
    graph = _generate("rhodesign_gvp_graph", graph_dimensions)
    assert validate_specialized(
        "rhodesign_gvp_graph", graph, graph_dimensions, {}
    )
    assert not bool((graph[1] & graph[2]).any())
    assert bool((graph[1].sum(dim=-1) >= 2).all())


def test_rhofold_refinenet_uses_legal_tokens_and_linked_atom_count() -> None:
    dimensions = {
        "batch_size": 1,
        "msa_depth": 128,
        "residue_count": 16,
        "atom_count": 368,
        "token_content": "special_token_mix",
        "rna_coordinate_geometry": "rigidly_transformed",
        "coordinate_scale_angstrom": 1.0,
    }
    settings = {"atoms_per_residue": 23, "vocab_size": 17, "padding_idx": 1}
    values = _generate("rhofold_refinenet", dimensions, settings)
    assert validate_specialized(
        "rhofold_refinenet", values, dimensions, settings
    )
    assert values[0].shape == (1, 128, 16)
    assert values[1].shape == (1, 368, 3)


@pytest.mark.parametrize("kind", ["torchmd_attention", "torchmd_neighbor"])
def test_torchmd_generators_link_partition_distance_and_rbf(kind: str) -> None:
    dimensions = {
        "system_count": 2,
        "atoms_per_system": 24,
        "neighbor_count": 8,
        "node_count": 48,
        "edge_count": 384,
        "distance_domain": "uniform_cutoff_interior",
        "graph_topology": "seeded_irregular_offsets",
    }
    if kind == "torchmd_attention":
        dimensions.update(
            feature_distribution="laplace", rotation="seeded_uniform_so3"
        )
    else:
        dimensions.update(
            atomic_numbers="seeded_categories",
            node_feature_distribution="uniform",
        )
    first = _generate(kind, dimensions)
    second = _generate(kind, dimensions)
    _assert_nested_equal(first, second)
    assert validate_specialized(kind, first, dimensions, {})

    corrupted = list(first)
    corrupted[4] = first[4].clone()
    corrupted[4][0, 0] += 0.25
    with pytest.raises(ValueError, match="not derived"):
        validate_specialized(kind, corrupted, dimensions, {})


def test_diffdock_generator_uses_task_spherical_harmonics_when_available() -> None:
    pytest.importorskip("e3nn")
    pytest.importorskip("torch_scatter")
    task = _LEVEL2 / "034_TensorProductConvLayer__diffdock_v1_1_score_official/reference.py"
    dimensions = {
        "ligand_node_count": 4,
        "receptor_node_count": 6,
        "total_node_count": 10,
        "ligand_edge_count": 20,
        "cross_edge_count": 24,
        "receptor_edge_count": 30,
        "total_edge_count": 98,
        "node_feature_distribution": "normal",
        "coordinate_scale_angstrom": 0.5,
    }
    settings = {"spherical_harmonics": {"degrees": [0, 1, 2]}}
    try:
        values = _generate(
            "diffdock_tensor_product", dimensions, settings, task=task
        )
    except ModuleNotFoundError as error:
        pytest.skip(f"Optional DiffDock dependency unavailable: {error}")
    assert validate_specialized(
        "diffdock_tensor_product", values, dimensions, settings
    )


def test_conv_se3_generator_builds_basis_when_dependencies_are_available() -> None:
    pytest.importorskip("dgl")
    task = (
        _LEVEL2
        / "048_ConvSE3__rfdiffusion_base_official/01_pooled_self_interaction/reference.py"
    )
    dimensions = {
        "node_count": 12,
        "edge_count": 132,
        "input_distribution": "uniform",
        "input_scale": 0.5,
        "coordinate_scale": 0.5,
    }
    settings = {
        "node_channels": {0: 32, 1: 32},
        "edge_channels": 33,
        "basis": {"required_keys": ["out0_fused", "out1_fused"]},
    }
    try:
        values = _generate("conv_se3", dimensions, settings, task=task)
    except ModuleNotFoundError as error:
        pytest.skip(f"Optional RFdiffusion SE(3) dependency unavailable: {error}")
    assert validate_specialized("conv_se3", values, dimensions, settings)
