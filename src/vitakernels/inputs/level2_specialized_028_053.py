"""Specialized deterministic generators for Level-2 tasks 028--053.

The public entry points deliberately accept plain mappings so this module can
be called by the level-agnostic generator without importing specification
modules.  Randomness is sourced exclusively from the supplied CPU generator.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch
import torch.nn.functional as F

from vitakernels.evaluation.runtime import load_module


_SUPPORTED_KINDS = frozenset(
    {
        "diffdock_tensor_product",
        "mace_zbl",
        "openfold_attention",
        "pocket2mol_attention_edges",
        "pocket2mol_message",
        "pocket2mol_frontier",
        "pocket2mol_position",
        "proteinmpnn_enc_layer",
        "proteinmpnn_features",
        "rfdiffusion_str2str",
        "conv_se3",
        "rhodesign_dihedral",
        "rhodesign_gvp_graph",
        "rhofold_refinenet",
        "torchmd_attention",
        "torchmd_neighbor",
    }
)


def _device(value: torch.device | str) -> torch.device:
    return value if isinstance(value, torch.device) else torch.device(value)


def _integer(dimensions: Mapping[str, Any], name: str) -> int:
    value = dimensions[name]
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _check_derived(dimensions: Mapping[str, Any], name: str, expected: int) -> None:
    if name not in dimensions:
        return
    value = dimensions[name]
    if isinstance(value, int) and not isinstance(value, bool) and value != expected:
        raise ValueError(f"{name} must be {expected}, got {value}")


def _family(dimensions: Mapping[str, Any], *names: str) -> str:
    for name in names:
        value = dimensions.get(name)
        if value in {"normal", "uniform", "laplace"}:
            return str(value)
    return "normal"


def _activation_cpu(
    shape: Sequence[int],
    *,
    generator: torch.Generator,
    family: str = "normal",
    dtype: torch.dtype = torch.float32,
    scale: float = 1.0,
) -> torch.Tensor:
    shape = tuple(int(item) for item in shape)
    if family == "normal":
        value = torch.randn(shape, generator=generator, dtype=dtype)
    elif family == "uniform":
        value = torch.rand(shape, generator=generator, dtype=dtype)
        value = value.mul(2.0).sub(1.0).mul(math.sqrt(3.0))
    elif family == "laplace":
        uniform = torch.rand(shape, generator=generator, dtype=dtype)
        centered = uniform.sub(0.5).clamp(-0.499999, 0.499999)
        value = -torch.sign(centered) * torch.log1p(-2.0 * centered.abs())
        value = value.div(math.sqrt(2.0))
    else:
        raise ValueError(f"Unsupported centered distribution {family!r}")
    return value.mul(scale)


def _activation(
    shape: Sequence[int],
    *,
    generator: torch.Generator,
    device: torch.device,
    family: str = "normal",
    dtype: torch.dtype = torch.float32,
    scale: float = 1.0,
) -> torch.Tensor:
    return _activation_cpu(
        shape, generator=generator, family=family, dtype=dtype, scale=scale
    ).to(device=device)


def _uniform_cpu(
    shape: Sequence[int],
    *,
    generator: torch.Generator,
    low: float,
    high: float,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    return torch.rand(tuple(shape), generator=generator, dtype=dtype).mul(
        high - low
    ).add(low)


def _rotation_cpu(
    *, generator: torch.Generator, dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    quaternion = torch.randn(4, generator=generator, dtype=dtype)
    quaternion = quaternion / quaternion.norm().clamp_min(torch.finfo(dtype).eps)
    w, x, y, z = quaternion.unbind()
    return torch.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - z * w),
            2 * (x * z + y * w),
            2 * (x * y + z * w),
            1 - 2 * (x * x + z * z),
            2 * (y * z - x * w),
            2 * (x * z - y * w),
            2 * (y * z + x * w),
            1 - 2 * (x * x + y * y),
        )
    ).reshape(3, 3)


def _rotate(values: torch.Tensor, rotation: torch.Tensor) -> torch.Tensor:
    return torch.einsum("ij,...j->...i", rotation, values)


def _translation_cpu(
    *, generator: torch.Generator, scale: float = 1.0
) -> torch.Tensor:
    return _activation_cpu((3,), generator=generator, scale=scale)


def _strided_copy(value: torch.Tensor, stride: Sequence[int]) -> torch.Tensor:
    target = torch.empty_strided(
        value.shape,
        tuple(int(item) for item in stride),
        dtype=value.dtype,
        device=value.device,
    )
    target.copy_(value)
    return target


def _offset_cycle_edges(node_count: int, edge_count: int) -> torch.Tensor:
    source = torch.arange(edge_count, dtype=torch.int64).remainder(node_count)
    hops = (
        torch.arange(edge_count, dtype=torch.int64)
        .div(node_count, rounding_mode="floor")
        .remainder(node_count - 1)
        .add(1)
    )
    target = (source + hops).remainder(node_count)
    return torch.stack((source, target))


def _complete_directed_edges(node_count: int, *, offset: int = 0) -> torch.Tensor:
    nodes = torch.arange(node_count, dtype=torch.int64)
    source, target = torch.meshgrid(nodes, nodes, indexing="ij")
    keep = source != target
    return torch.stack((source[keep] + offset, target[keep] + offset))


def _linked_vector_features(
    count: int,
    channels: int,
    *,
    generator: torch.Generator,
    device: torch.device,
    family: str,
    rotation: torch.Tensor,
    captured_stride: bool,
) -> torch.Tensor:
    values = _activation_cpu(
        (count, channels, 3), generator=generator, family=family
    )
    values = _rotate(values, rotation).to(device=device)
    if captured_stride:
        values = _strided_copy(values, (channels * 3, 1, channels))
    return values


def _subset_indices(
    node_count: int,
    count: int,
    mode: str,
    *,
    generator: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    if count > node_count:
        raise ValueError("A unique subset cannot be larger than its population")
    if mode == "prefix":
        values = torch.arange(count, dtype=torch.int64)
    elif mode == "spaced":
        values = torch.linspace(0, node_count - 1, count, dtype=torch.float64)
        values = values.round().to(torch.int64)
        if values.unique().numel() != count:
            values = torch.arange(count, dtype=torch.int64).mul(node_count).div(
                count, rounding_mode="floor"
            )
    elif mode == "seeded_subset":
        values = torch.randperm(node_count, generator=generator)[:count]
    else:
        raise ValueError(f"Unknown subset mode {mode!r}")
    return values.to(device=device)


def _proper_positions_cpu(
    count: int,
    *,
    generator: torch.Generator,
    scale: float,
    separation: float = 1.0,
) -> torch.Tensor:
    index = torch.arange(count, dtype=torch.float32)
    positions = torch.stack(
        (
            index * separation,
            torch.sin(index * 0.73),
            torch.cos(index * 0.41),
        ),
        dim=-1,
    )
    positions = positions * scale
    positions += _activation_cpu(
        positions.shape, generator=generator, scale=0.04 * max(scale, 0.1)
    )
    return positions


def _diffdock_tensor_product(
    task_module_path: Path,
    dimensions: Mapping[str, Any],
    settings: Mapping[str, Any],
    generator: torch.Generator,
    device: torch.device,
) -> list[Any]:
    ligand_nodes = _integer(dimensions, "ligand_node_count")
    receptor_nodes = _integer(dimensions, "receptor_node_count")
    ligand_edges = _integer(dimensions, "ligand_edge_count")
    cross_edges = _integer(dimensions, "cross_edge_count")
    receptor_edges = _integer(dimensions, "receptor_edge_count")
    if cross_edges != ligand_nodes * receptor_nodes:
        raise ValueError("DiffDock cross edges must form a complete bipartite group")
    if receptor_edges != receptor_nodes * (receptor_nodes - 1):
        raise ValueError("DiffDock receptor edges must be complete directed no-self")
    total_nodes = ligand_nodes + receptor_nodes
    total_edges = ligand_edges + 2 * cross_edges + receptor_edges
    _check_derived(dimensions, "total_node_count", total_nodes)
    _check_derived(dimensions, "total_edge_count", total_edges)

    family = _family(dimensions, "node_feature_distribution")
    node_attr = _activation(
        (total_nodes, 118), generator=generator, device=device, family=family
    )
    scale = float(dimensions.get("coordinate_scale_angstrom", 1.0))
    ligand_pos = _proper_positions_cpu(
        ligand_nodes, generator=generator, scale=scale, separation=0.65
    )
    receptor_pos = _proper_positions_cpu(
        receptor_nodes, generator=generator, scale=scale, separation=0.8
    )
    receptor_pos += torch.tensor([0.35, 2.5, -1.25]) * scale
    positions = torch.cat((ligand_pos, receptor_pos), dim=0).to(device=device)

    ligand_index = _offset_cycle_edges(ligand_nodes, ligand_edges)
    ligand_ids = torch.arange(ligand_nodes, dtype=torch.int64)
    receptor_ids = torch.arange(receptor_nodes, dtype=torch.int64) + ligand_nodes
    cross_source, cross_target = torch.meshgrid(
        ligand_ids, receptor_ids, indexing="ij"
    )
    cross_index = torch.stack((cross_source.reshape(-1), cross_target.reshape(-1)))
    receptor_index = _complete_directed_edges(receptor_nodes, offset=ligand_nodes)
    reverse_cross = cross_index.flip(0)
    groups = [ligand_index, cross_index, receptor_index, reverse_cross]
    edge_index = torch.cat(groups, dim=1).to(device=device)

    edge_attr_0 = _activation(
        (ligand_edges, 144), generator=generator, device=device, family=family
    )
    edge_attr_1 = _activation(
        (cross_edges, 144), generator=generator, device=device, family=family
    )
    edge_attr_2 = _activation(
        (receptor_edges, 144), generator=generator, device=device, family=family
    )
    edge_attrs = [edge_attr_0, edge_attr_1, edge_attr_2, edge_attr_1.clone()]

    displacements = positions[edge_index[1]] - positions[edge_index[0]]
    task_module = load_module(
        task_module_path, role="level2_diffdock_specialized_input"
    )
    spherical = task_module.o3.spherical_harmonics(
        settings.get("spherical_harmonics", {}).get("degrees", [0, 1, 2]),
        displacements,
        normalize=True,
        normalization="component",
    ).to(dtype=torch.float32)
    group_cutoffs = torch.cat(
        (
            torch.full((ligand_edges,), 5.0, device=device),
            torch.full((cross_edges,), 80.0, device=device),
            torch.full((receptor_edges,), 30.0, device=device),
            torch.full((cross_edges,), 80.0, device=device),
        )
    )
    normalized = (displacements.norm(dim=-1) * math.pi / group_cutoffs).clamp_max(
        math.pi
    )
    edge_weight = (0.5 * (torch.cos(normalized) + 1.0)).unsqueeze(-1)
    return [node_attr, edge_index, edge_attrs, spherical, edge_weight]


def _mace_edges(node_count: int, edge_count: int, topology: str) -> torch.Tensor:
    if topology == "complete_directed":
        edges = _complete_directed_edges(node_count)
    elif topology == "offset_cycle":
        edges = _offset_cycle_edges(node_count, edge_count)
    elif topology == "bidirectional_chain":
        nodes = torch.arange(node_count - 1, dtype=torch.int64)
        base = torch.cat(
            (
                torch.stack((nodes, nodes + 1)),
                torch.stack((nodes + 1, nodes)),
            ),
            dim=1,
        )
        repeats = math.ceil(edge_count / base.shape[1])
        edges = base.repeat(1, repeats)[:, :edge_count]
    else:
        raise ValueError(f"Unknown MACE topology {topology!r}")
    if edges.shape[1] != edge_count:
        raise ValueError("MACE topology does not match edge_count")
    return edges


def _mace_zbl(
    _task_module_path: Path,
    dimensions: Mapping[str, Any],
    _settings: Mapping[str, Any],
    generator: torch.Generator,
    device: torch.device,
) -> list[Any]:
    node_count = _integer(dimensions, "node_count")
    edge_count = _integer(dimensions, "edge_count")
    topology = str(dimensions.get("graph_topology", "offset_cycle"))
    edge_index_cpu = _mace_edges(node_count, edge_count, topology)

    assignment = str(dimensions.get("element_assignment", "alternating"))
    if assignment == "alternating":
        species = torch.arange(node_count, dtype=torch.int64).remainder(2)
    elif assignment == "seeded_balanced":
        species = torch.arange(node_count, dtype=torch.int64).remainder(2)
        species = species[torch.randperm(node_count, generator=generator)]
    else:
        raise ValueError(f"Unknown MACE element assignment {assignment!r}")
    node_attrs = F.one_hot(species, 2).to(torch.float64)
    radii = torch.tensor([0.31, 0.76], dtype=torch.float64)
    edge_cutoff = radii[species[edge_index_cpu[0]]] + radii[
        species[edge_index_cpu[1]]
    ]
    regime = str(dimensions.get("distance_regime", "uniform"))
    random = torch.rand((edge_count,), generator=generator, dtype=torch.float64)
    if regime == "near_repulsive":
        distance = 0.30 + 0.15 * random
    elif regime == "uniform":
        distance = torch.maximum(
            torch.full_like(edge_cutoff, 0.30), edge_cutoff * (0.45 + 0.40 * random)
        )
    elif regime == "near_cutoff":
        distance = edge_cutoff * (0.85 + 0.13 * random)
    else:
        raise ValueError(f"Unknown ZBL distance regime {regime!r}")
    distance = distance.clamp(min=0.30, max=2.0).unsqueeze(-1)
    return [
        distance.to(device=device),
        node_attrs.to(device=device),
        edge_index_cpu.to(device=device),
        torch.tensor([1, 6], dtype=torch.int64, device=device),
    ]


def _validity_mask(rows: int, columns: int, pattern: str) -> torch.Tensor:
    valid = torch.ones((rows, columns), dtype=torch.bool)
    if pattern == "all_valid":
        return valid
    if pattern == "right_padding":
        for row in range(rows):
            length = max(1, columns - max(1, columns // 4) - (row % 2))
            valid[row, length:] = False
        return valid
    if pattern == "interior_holes":
        row = torch.arange(rows).unsqueeze(1)
        column = torch.arange(columns).unsqueeze(0)
        valid = (row + 2 * column).remainder(7) != 0
        valid[:, 0] = True
        return valid
    raise ValueError(f"Unknown mask pattern {pattern!r}")


def _openfold_attention(
    _task_module_path: Path,
    dimensions: Mapping[str, Any],
    settings: Mapping[str, Any],
    generator: torch.Generator,
    device: torch.device,
) -> list[Any]:
    msa_depth = _integer(dimensions, "msa_depth")
    residues = _integer(dimensions, "residue_count")
    variant = str(settings["variant"])
    family = _family(dimensions, "state_distribution")
    pattern = str(dimensions.get("mask_pattern", "all_valid"))
    if variant == "msa_row_pair_bias":
        shape = (msa_depth, residues, 256)
        flash_mask_cpu = _validity_mask(msa_depth, residues, pattern)
        additive_cpu = torch.where(
            flash_mask_cpu,
            torch.zeros((), dtype=torch.float32),
            torch.full((), float(settings.get("additive_mask_value", -1.0e9))),
        ).reshape(msa_depth, 1, 1, residues)
        pair_family = _family(dimensions, "pair_bias_distribution")
        pair_bias = _activation(
            (1, 8, residues, residues),
            generator=generator,
            device=device,
            family=pair_family,
        )
        biases = [additive_cpu.to(device=device), pair_bias]
    elif variant == "msa_column_mask_bias":
        shape = (residues, msa_depth, 256)
        flash_mask_cpu = _validity_mask(residues, msa_depth, pattern)
        additive_cpu = torch.where(
            flash_mask_cpu,
            torch.zeros((), dtype=torch.float32),
            torch.full((), float(settings.get("additive_mask_value", -1.0e9))),
        ).reshape(residues, 1, 1, msa_depth)
        biases = [additive_cpu.to(device=device)]
    else:
        raise ValueError(f"Unknown OpenFold attention variant {variant!r}")
    states = _activation(
        shape, generator=generator, device=device, family=family
    )
    flash_mask = flash_mask_cpu.to(device=device, dtype=torch.float32)
    return [
        states,
        states,
        biases,
        False,
        False,
        False,
        False,
        int(dimensions.get("lma_q_chunk", 1024)),
        int(dimensions.get("lma_kv_chunk", 4096)),
        False,
        flash_mask,
    ]


def _square_partition(total: int, square_total: int, max_groups: int) -> list[int]:
    def search(remaining: int, squares: int, upper: int, groups: int) -> list[int] | None:
        if remaining == 0:
            return [] if squares == 0 else None
        if groups == 0 or squares < remaining:
            return None
        for size in range(min(upper, remaining), 0, -1):
            rest = search(remaining - size, squares - size * size, size, groups - 1)
            if rest is not None:
                return [size, *rest]
        return None

    result = search(total, square_total, total, max_groups)
    if result is None:
        raise ValueError(
            f"Cannot partition {total} edges into attention groups with {square_total} pairs"
        )
    return result


def _pocket_positions_vectors(
    node_count: int,
    vector_count: int,
    vector_channels: int,
    *,
    generator: torch.Generator,
    device: torch.device,
    family: str,
    scale: float,
    captured_stride: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    rotation = _rotation_cpu(generator=generator)
    positions = _proper_positions_cpu(
        node_count, generator=generator, scale=scale, separation=0.7
    )
    positions = _rotate(positions, rotation)
    positions += _translation_cpu(generator=generator, scale=scale)
    vectors = _linked_vector_features(
        vector_count,
        vector_channels,
        generator=generator,
        device=device,
        family=family,
        rotation=rotation,
        captured_stride=captured_stride,
    )
    return positions.to(device=device), vectors


def _pocket2mol_attention_edges(
    _task_module_path: Path,
    dimensions: Mapping[str, Any],
    settings: Mapping[str, Any],
    generator: torch.Generator,
    device: torch.device,
) -> list[Any]:
    nodes = _integer(dimensions, "compose_node_count")
    edges = _integer(dimensions, "edge_count")
    pairs = _integer(dimensions, "attention_pair_count")
    family = _family(dimensions, "edge_feature_distribution")
    scale = float(dimensions.get("coordinate_scale_angstrom", 1.0))
    positions, vectors = _pocket_positions_vectors(
        nodes,
        edges,
        32,
        generator=generator,
        device=device,
        family=family,
        scale=scale,
        captured_stride=True,
    )
    scalar = _activation(
        (edges, 128), generator=generator, device=device, family=family
    )
    group_sizes = _square_partition(edges, pairs, nodes)
    rows: list[torch.Tensor] = []
    columns: list[torch.Tensor] = []
    pair_i: list[torch.Tensor] = []
    pair_j: list[torch.Tensor] = []
    triangle_a: list[torch.Tensor] = []
    triangle_b: list[torch.Tensor] = []
    offset = 0
    for query, count in enumerate(group_sizes):
        local_columns = (
            torch.arange(count, dtype=torch.int64) + query * max(1, count - 1)
        ).remainder(nodes)
        rows.append(torch.full((count,), query, dtype=torch.int64))
        columns.append(local_columns)
        ids = torch.arange(offset, offset + count, dtype=torch.int64)
        left, right = torch.meshgrid(ids, ids, indexing="ij")
        pair_i.append(left.reshape(-1))
        pair_j.append(right.reshape(-1))
        left_node, right_node = torch.meshgrid(
            local_columns, local_columns, indexing="ij"
        )
        triangle_a.append(left_node.reshape(-1))
        triangle_b.append(right_node.reshape(-1))
        offset += count
    edge_index = torch.stack((torch.cat(rows), torch.cat(columns))).to(device=device)
    edge_pairs = torch.stack((torch.cat(pair_i), torch.cat(pair_j))).to(device=device)
    triangle_index = torch.stack(
        (torch.cat(triangle_a), torch.cat(triangle_b))
    ).to(device=device)
    triangle_type = torch.full((pairs,), -1, dtype=torch.int64, device=device)
    same = triangle_index[0] == triangle_index[1]
    connected = (triangle_index[0] - triangle_index[1]).abs() == 1
    triangle_type[same] = 0
    triangle_type[connected] = 1
    categories = torch.tensor(
        settings.get("triangle_types", {}).get("categories", [-1, 0, 1, 2, 3]),
        dtype=torch.int64,
        device=device,
    )
    triangle_features = (triangle_type[:, None] == categories[None, :]).to(
        torch.int64
    )
    return [
        (scalar, vectors),
        edge_index,
        positions,
        edge_pairs,
        triangle_index,
        triangle_features,
    ]


def _pocket2mol_message(
    _task_module_path: Path,
    dimensions: Mapping[str, Any],
    settings: Mapping[str, Any],
    generator: torch.Generator,
    device: torch.device,
) -> list[Any]:
    nodes = _integer(dimensions, "node_count")
    messages = _integer(dimensions, "message_count")
    family = _family(dimensions, "feature_distribution")
    rotation = _rotation_cpu(generator=generator)
    node_scalar = _activation(
        (nodes, 256), generator=generator, device=device, family=family
    )
    node_vector = _linked_vector_features(
        nodes,
        64,
        generator=generator,
        device=device,
        family=family,
        rotation=rotation,
        captured_stride=False,
    )
    edge_scalar = _activation(
        (messages, 64), generator=generator, device=device, family=family
    )
    edge_vector = _linked_vector_features(
        messages,
        64,
        generator=generator,
        device=device,
        family=family,
        rotation=rotation,
        captured_stride=True,
    )
    edge_nodes = torch.arange(messages, dtype=torch.int64).remainder(nodes)
    if messages > nodes:
        tail = torch.randperm(nodes, generator=generator)
        edge_nodes[-nodes:] = tail
    regime = str(dimensions.get("distance_domain", "within_cutoff"))
    if regime == "within_cutoff":
        distance = _uniform_cpu(
            (messages, 1), generator=generator, low=0.2, high=8.0
        )
    elif regime == "near_cutoff":
        distance = _uniform_cpu(
            (messages, 1), generator=generator, low=8.5, high=9.9
        )
    elif regime == "mixed_beyond_cutoff":
        distance = _uniform_cpu(
            (messages, 1), generator=generator, low=0.2, high=9.8
        )
        distance[::2] = _uniform_cpu(
            (math.ceil(messages / 2), 1), generator=generator, low=10.2, high=12.0
        )
    else:
        raise ValueError(f"Unknown Pocket2Mol distance domain {regime!r}")
    cutoff = float(settings.get("distance", {}).get("cutoff", 10.0))
    if cutoff != 10.0:
        raise ValueError("The selected Pocket2Mol MessageModule cutoff is 10.0")
    return [
        [node_scalar, node_vector],
        (edge_scalar, edge_vector),
        edge_nodes.to(device=device),
        distance.to(device=device),
        True,
    ]


def _pocket_node_features(
    nodes: int,
    *,
    dimensions: Mapping[str, Any],
    generator: torch.Generator,
    device: torch.device,
) -> tuple[list[torch.Tensor], torch.Tensor]:
    family = _family(dimensions, "feature_distribution")
    rotation = _rotation_cpu(generator=generator)
    scalar = _activation(
        (nodes, 256), generator=generator, device=device, family=family
    )
    vector = _linked_vector_features(
        nodes,
        64,
        generator=generator,
        device=device,
        family=family,
        rotation=rotation,
        captured_stride=False,
    )
    return [scalar, vector], rotation


def _pocket2mol_frontier(
    _task_module_path: Path,
    dimensions: Mapping[str, Any],
    _settings: Mapping[str, Any],
    generator: torch.Generator,
    device: torch.device,
) -> list[Any]:
    nodes = _integer(dimensions, "node_count")
    count = _integer(dimensions, "ligand_index_count")
    features, _ = _pocket_node_features(
        nodes, dimensions=dimensions, generator=generator, device=device
    )
    indices = _subset_indices(
        nodes,
        count,
        str(dimensions.get("ligand_subset", "seeded_subset")),
        generator=generator,
        device=device,
    )
    return [features, indices]


def _pocket2mol_position(
    _task_module_path: Path,
    dimensions: Mapping[str, Any],
    _settings: Mapping[str, Any],
    generator: torch.Generator,
    device: torch.device,
) -> list[Any]:
    nodes = _integer(dimensions, "node_count")
    focal = _integer(dimensions, "focal_count")
    features, rotation = _pocket_node_features(
        nodes, dimensions=dimensions, generator=generator, device=device
    )
    indices = _subset_indices(
        nodes,
        focal,
        str(dimensions.get("focal_subset", "seeded_subset")),
        generator=generator,
        device=device,
    )
    scale = float(dimensions.get("coordinate_scale_angstrom", 1.0))
    positions = _proper_positions_cpu(
        nodes, generator=generator, scale=scale, separation=0.7
    )
    positions = _rotate(positions, rotation)
    positions += _translation_cpu(generator=generator, scale=scale)
    return [features, indices, positions.to(device=device)]


def _protein_valid_mask(batch: int, length: int, pattern: str) -> torch.Tensor:
    mask = torch.ones((batch, length), dtype=torch.float32)
    if pattern == "all_valid":
        return mask
    if pattern == "right_padding":
        for item in range(batch):
            valid = max(1, length - length // 4 - item)
            mask[item, valid:] = 0.0
        return mask
    if pattern in {"interior_holes", "interior_missing"}:
        positions = torch.arange(length)
        for item in range(batch):
            mask[item, (positions + item).remainder(7) == 3] = 0.0
            mask[item, :2] = 1.0
        return mask
    raise ValueError(f"Unknown ProteinMPNN mask pattern {pattern!r}")


def _protein_neighbors(
    batch: int,
    length: int,
    neighbors: int,
    topology: str,
    *,
    generator: torch.Generator,
) -> torch.Tensor:
    result = torch.empty((batch, length, neighbors), dtype=torch.int64)
    regular_offsets = [0]
    distance = 1
    while len(regular_offsets) < neighbors:
        regular_offsets.append(distance)
        if len(regular_offsets) < neighbors:
            regular_offsets.append(-distance)
        distance += 1
    regular = torch.tensor(regular_offsets[:neighbors], dtype=torch.int64)
    for item in range(batch):
        for residue in range(length):
            use_irregular = topology == "irregular" or (
                topology == "mixed_chain_local" and (residue + item) % 2 == 1
            )
            if use_irregular:
                others = torch.cat(
                    (torch.arange(residue), torch.arange(residue + 1, length))
                )
                others = others[torch.randperm(length - 1, generator=generator)]
                values = torch.cat((torch.tensor([residue]), others))[:neighbors]
            elif topology in {"local_offset", "mixed_chain_local"}:
                values = (residue + regular).remainder(length)
            else:
                raise ValueError(f"Unknown ProteinMPNN neighbor topology {topology!r}")
            result[item, residue] = values
    return result


def _proteinmpnn_enc_layer(
    _task_module_path: Path,
    dimensions: Mapping[str, Any],
    _settings: Mapping[str, Any],
    generator: torch.Generator,
    device: torch.device,
) -> list[Any]:
    batch = _integer(dimensions, "batch_size")
    length = _integer(dimensions, "residue_count")
    neighbors = _integer(dimensions, "neighbor_count")
    if neighbors != min(48, length):
        raise ValueError("ProteinMPNN neighbor_count must equal min(48, residue_count)")
    family = _family(dimensions, "feature_distribution")
    node = _activation(
        (batch, length, 128), generator=generator, device=device, family=family
    )
    edge = _activation(
        (batch, length, neighbors, 128),
        generator=generator,
        device=device,
        family=family,
    )
    index = _protein_neighbors(
        batch,
        length,
        neighbors,
        str(dimensions.get("neighbor_topology", "local_offset")),
        generator=generator,
    ).to(device=device)
    mask = _protein_valid_mask(
        batch, length, str(dimensions.get("mask_pattern", "all_valid"))
    ).to(device=device)
    gathered = torch.gather(mask, 1, index.reshape(batch, -1)).reshape(
        batch, length, neighbors
    )
    attention_mask = mask.unsqueeze(-1) * gathered
    return [node, edge, index, mask, attention_mask]


_PROTEIN_LOCAL_ATOMS = torch.tensor(
    [
        [-1.20, 0.42, -0.12],
        [0.00, 0.00, 0.00],
        [1.48, 0.28, 0.18],
        [2.08, 1.18, 0.36],
    ],
    dtype=torch.float32,
)


def _proteinmpnn_features(
    _task_module_path: Path,
    dimensions: Mapping[str, Any],
    _settings: Mapping[str, Any],
    generator: torch.Generator,
    device: torch.device,
) -> list[Any]:
    batch = _integer(dimensions, "batch_size")
    length = _integer(dimensions, "residue_count")
    neighbors = _integer(dimensions, "neighbor_count")
    if neighbors != min(48, length):
        raise ValueError("ProteinMPNN neighbor_count must equal min(48, residue_count)")
    geometry = str(dimensions.get("backbone_geometry", "idealized_backbone"))
    mask = _protein_valid_mask(
        batch, length, str(dimensions.get("mask_pattern", "all_valid"))
    )
    chain_mode = str(dimensions.get("chain_labels", "one_chain"))
    residue_mode = str(dimensions.get("residue_index", "single_chain"))
    two_chains = chain_mode == "two_chains" or residue_mode == "two_chain_with_gap"
    chain = torch.zeros((batch, length), dtype=torch.int64)
    if two_chains:
        chain[:, length // 2 :] = 1
    residue_index = torch.arange(length, dtype=torch.int64).expand(batch, -1).clone()
    if two_chains:
        residue_index[:, length // 2 :] += 100

    coords = torch.empty((batch, length, 4, 3), dtype=torch.float32)
    residue = torch.arange(length, dtype=torch.float32)
    origins = torch.stack(
        (3.80 * residue, 0.45 * torch.sin(0.6 * residue), 0.35 * torch.cos(0.4 * residue)),
        dim=-1,
    )
    for item in range(batch):
        coords[item] = origins[:, None, :] + _PROTEIN_LOCAL_ATOMS[None, :, :]
        if geometry in {"perturbed_backbone", "multi_chain_rigid_transform"}:
            coords[item] += _activation_cpu(
                (length, 4, 3), generator=generator, scale=0.04
            )
        if geometry == "multi_chain_rigid_transform":
            for label in range(2 if two_chains else 1):
                selected = chain[item] == label
                rotation = _rotation_cpu(generator=generator)
                center = coords[item, selected, 1].mean(dim=0)
                translated = coords[item, selected] - center
                coords[item, selected] = _rotate(translated, rotation) + center
                coords[item, selected] += _translation_cpu(
                    generator=generator, scale=2.0
                )
        elif geometry != "idealized_backbone" and geometry != "perturbed_backbone":
            raise ValueError(f"Unknown ProteinMPNN backbone geometry {geometry!r}")

    if two_chains:
        for item in range(batch):
            for label in (0, 1):
                if int((mask[item].bool() & (chain[item] == label)).sum()) < 2:
                    positions = torch.where(chain[item] == label)[0][:2]
                    mask[item, positions] = 1.0
    return [
        coords.to(device=device),
        mask.to(device=device),
        residue_index.to(device=device),
        chain.to(device=device),
    ]


_RF_LOCAL_BACKBONE = torch.tensor(
    [[-1.20, 0.40, -0.10], [0.0, 0.0, 0.0], [1.45, 0.30, 0.20]],
    dtype=torch.float32,
)


def _rfdiffusion_str2str(
    _task_module_path: Path,
    dimensions: Mapping[str, Any],
    _settings: Mapping[str, Any],
    generator: torch.Generator,
    device: torch.device,
) -> list[Any]:
    batch = _integer(dimensions, "batch_size")
    depth = _integer(dimensions, "msa_depth")
    length = _integer(dimensions, "residue_count")
    if batch != 1 or depth != 8:
        raise ValueError("The selected RFdiffusion Str2Str contract fixes B=1 and M=8")
    family = _family(dimensions, "representation_distribution")
    msa = _activation(
        (batch, depth, length, 64),
        generator=generator,
        device=device,
        family=family,
    )
    pair = _activation(
        (batch, length, length, 128),
        generator=generator,
        device=device,
        family=family,
    )
    state = _activation(
        (batch, length, 8), generator=generator, device=device, family=family
    )
    rotations = torch.stack(
        [_rotation_cpu(generator=generator) for _ in range(length)], dim=0
    ).unsqueeze(0)
    residue = torch.arange(length, dtype=torch.float32)
    translations = torch.stack(
        (3.8 * residue, 0.5 * torch.sin(0.5 * residue), 0.3 * torch.cos(0.3 * residue)),
        dim=-1,
    ).unsqueeze(0)
    local = _RF_LOCAL_BACKBONE.expand(batch, length, -1, -1).clone()
    geometry = str(dimensions.get("backbone_geometry", "idealized_backbone"))
    if geometry == "perturbed_backbone":
        local += _activation_cpu(local.shape, generator=generator, scale=0.035)
        local[:, :, 1] = 0.0
    elif geometry not in {"idealized_backbone", "rigidly_transformed_backbone"}:
        raise ValueError(f"Unknown RFdiffusion geometry {geometry!r}")
    xyz = torch.einsum("blij,blaj->blai", rotations, local) + translations[:, :, None]
    if geometry == "rigidly_transformed_backbone":
        global_rotation = _rotation_cpu(generator=generator)
        global_translation = _translation_cpu(generator=generator, scale=2.0)
        rotations = torch.einsum("ij,bljk->blik", global_rotation, rotations)
        translations = _rotate(translations, global_rotation) + global_translation
        xyz = _rotate(xyz, global_rotation) + global_translation

    residue_index = torch.arange(length, dtype=torch.int64).unsqueeze(0)
    if str(dimensions.get("residue_index", "contiguous")) == "single_gap":
        residue_index[:, length // 2 :] += 100
    motif_mode = str(dimensions.get("motif_mask", "none"))
    motif = torch.zeros(length, dtype=torch.bool)
    if motif_mode == "contiguous_segment":
        start = length // 3
        motif[start : start + max(1, length // 4)] = True
    elif motif_mode == "scattered":
        motif[1::4] = True
    elif motif_mode != "none":
        raise ValueError(f"Unknown RFdiffusion motif mode {motif_mode!r}")
    motif[-1] = False
    return [
        msa,
        pair,
        rotations.to(device=device),
        translations.to(device=device),
        xyz.to(device=device),
        state,
        residue_index.to(device=device),
        motif.to(device=device),
    ]


def _conv_se3(
    task_module_path: Path,
    dimensions: Mapping[str, Any],
    settings: Mapping[str, Any],
    generator: torch.Generator,
    device: torch.device,
) -> list[Any]:
    nodes = _integer(dimensions, "node_count")
    expected_edges = nodes * (nodes - 1)
    _check_derived(dimensions, "edge_count", expected_edges)
    task_module = load_module(task_module_path, role="level2_conv_se3_specialized_input")
    edge_index = _complete_directed_edges(nodes)
    graph = task_module.dgl.graph(
        (edge_index[0], edge_index[1]), num_nodes=nodes
    ).to(device)
    scale = float(dimensions.get("coordinate_scale", 1.0))
    rotation = _rotation_cpu(generator=generator)
    positions = _proper_positions_cpu(
        nodes, generator=generator, scale=scale, separation=0.55
    )
    positions = _rotate(positions, rotation).to(device=device)
    source, target = graph.edges(order="eid")
    relative = positions[target] - positions[source]
    if bool((relative.norm(dim=-1) <= 1.0e-6).any()):
        raise ValueError("ConvSE3 relative positions must be nonzero")
    graph.edata["rel_pos"] = relative
    basis = task_module.get_basis(
        relative,
        max_degree=1,
        compute_gradients=False,
        use_pad_trick=False,
        amp=False,
    )
    basis = task_module.update_basis_with_fused(
        basis,
        max_degree=1,
        use_pad_trick=False,
        fully_fused=False,
    )
    family = _family(dimensions, "input_distribution")
    input_scale = float(dimensions.get("input_scale", 1.0))
    node_features: dict[str, torch.Tensor] = {}
    for degree, channels in settings["node_channels"].items():
        degree = int(degree)
        channels = int(channels)
        values = _activation_cpu(
            (nodes, channels, 2 * degree + 1),
            generator=generator,
            family=family,
            scale=input_scale,
        )
        if degree == 1:
            values = _rotate(values, rotation)
        node_features[str(degree)] = values.to(device=device)
    edge_features = {
        "0": _activation(
            (expected_edges, int(settings["edge_channels"]), 1),
            generator=generator,
            device=device,
            family=family,
            scale=input_scale,
        )
    }
    return [node_features, edge_features, graph, basis]


_RHO_ADJUNCT_TEMPLATE = torch.tensor(
    [
        [0.00, 0.00, 0.00],
        [1.00, 0.08, 0.02],
        [1.38, 0.94, 0.22],
        [2.10, 1.18, 1.02],
        [-0.52, 0.82, 0.34],
        [-1.14, 1.42, 0.88],
        [-1.58, 2.06, 0.16],
        [-2.16, 2.42, 0.76],
    ],
    dtype=torch.float32,
)


def _rhodesign_dihedral(
    _task_module_path: Path,
    dimensions: Mapping[str, Any],
    _settings: Mapping[str, Any],
    generator: torch.Generator,
    device: torch.device,
) -> list[Any]:
    batch = _integer(dimensions, "batch_size")
    length = _integer(dimensions, "residue_count")
    scale = float(dimensions.get("coordinate_scale_angstrom", 1.0))
    geometry = str(dimensions.get("rna_geometry", "template_like"))
    residue = torch.arange(length, dtype=torch.float32)
    origins = torch.stack(
        (2.8 * residue, 0.55 * torch.sin(0.6 * residue), 0.4 * torch.cos(0.5 * residue)),
        dim=-1,
    )
    coordinates = origins[None, :, None] + scale * _RHO_ADJUNCT_TEMPLATE[None, None]
    coordinates = coordinates.expand(batch, -1, -1, -1).clone()
    if geometry in {"bounded_perturbation", "rigidly_transformed"}:
        coordinates += _activation_cpu(
            coordinates.shape, generator=generator, scale=0.025 * scale
        )
    elif geometry != "template_like":
        raise ValueError(f"Unknown RhoDesign adjunct geometry {geometry!r}")
    for item in range(batch):
        rotation = _rotation_cpu(generator=generator)
        translation = _translation_cpu(generator=generator, scale=scale)
        coordinates[item] = _rotate(coordinates[item], rotation) + translation
    return [coordinates.to(device=device)]


_RHO_BACKBONE_TEMPLATE = torch.tensor(
    [[-1.15, 0.35, -0.08], [0.0, 0.0, 0.0], [1.40, 0.32, 0.22]],
    dtype=torch.float32,
)


def _rhodesign_gvp_graph(
    _task_module_path: Path,
    dimensions: Mapping[str, Any],
    _settings: Mapping[str, Any],
    generator: torch.Generator,
    device: torch.device,
) -> list[Any]:
    batch = _integer(dimensions, "batch_size")
    length = _integer(dimensions, "residue_count")
    _check_derived(dimensions, "flattened_node_count", batch * length)
    geometry = str(dimensions.get("backbone_geometry", "template_like"))
    residue = torch.arange(length, dtype=torch.float32)
    origins = torch.stack(
        (3.2 * residue, 0.55 * torch.sin(0.55 * residue), 0.35 * torch.cos(0.4 * residue)),
        dim=-1,
    )
    coords = origins[None, :, None] + _RHO_BACKBONE_TEMPLATE[None, None]
    coords = coords.expand(batch, -1, -1, -1).clone()
    if geometry in {"bounded_perturbation", "multi_graph_rigid_transform"}:
        coords += _activation_cpu(coords.shape, generator=generator, scale=0.035)
    elif geometry != "template_like":
        raise ValueError(f"Unknown RhoDesign GVP geometry {geometry!r}")
    for item in range(batch):
        rotation = _rotation_cpu(generator=generator)
        coords[item] = _rotate(coords[item], rotation)
        coords[item] += _translation_cpu(generator=generator, scale=2.0)

    padding = torch.zeros((batch, length), dtype=torch.bool)
    padding_mode = str(dimensions.get("padding_mask", "none"))
    if padding_mode == "right_padding":
        padding[:, max(2, 3 * length // 4) :] = True
    elif padding_mode == "mixed_batch_lengths":
        for item in range(batch):
            padding[item, max(2, length - length // 5 - item) :] = True
    elif padding_mode != "none":
        raise ValueError(f"Unknown RhoDesign padding pattern {padding_mode!r}")

    coord_mask = ~padding
    coordinate_mode = str(dimensions.get("coordinate_mask", "all_present"))
    if coordinate_mode == "interior_missing":
        coord_mask[:, 3::7] = False
    elif coordinate_mode == "scattered_missing":
        positions = torch.arange(length)
        for item in range(batch):
            coord_mask[item, (positions + item).remainder(6) == 2] = False
    elif coordinate_mode != "all_present":
        raise ValueError(f"Unknown RhoDesign coordinate mask {coordinate_mode!r}")
    coord_mask &= ~padding
    coord_mask[:, :2] = ~padding[:, :2]
    coords[~coord_mask] = 0.0

    confidence_mode = str(dimensions.get("confidence", "uniform"))
    if confidence_mode == "uniform":
        confidence = _uniform_cpu(
            (batch, length), generator=generator, low=0.0, high=1.0
        )
    elif confidence_mode == "high_confidence":
        confidence = _uniform_cpu(
            (batch, length), generator=generator, low=0.8, high=1.0
        )
    elif confidence_mode == "mixed_confidence":
        base = torch.linspace(0.05, 0.95, length).expand(batch, -1).clone()
        confidence = base[:, torch.randperm(length, generator=generator)]
    else:
        raise ValueError(f"Unknown RhoDesign confidence mode {confidence_mode!r}")
    confidence[padding] = 0.0
    return [
        coords.to(device=device),
        coord_mask.to(device=device),
        padding.to(device=device),
        confidence.to(device=device),
    ]


def _rna_atom_cloud(length: int, scale: float) -> torch.Tensor:
    residue = torch.arange(length, dtype=torch.float32)
    atom = torch.arange(23, dtype=torch.float32)
    origin = torch.stack(
        (3.0 * residue, 0.65 * torch.sin(0.45 * residue), 0.5 * torch.cos(0.35 * residue)),
        dim=-1,
    )
    local = torch.stack(
        (
            0.55 * torch.cos(2 * math.pi * atom / 23),
            0.55 * torch.sin(2 * math.pi * atom / 23),
            0.08 * atom,
        ),
        dim=-1,
    )
    return (origin[:, None] + local[None]) * scale


def _rhofold_refinenet(
    _task_module_path: Path,
    dimensions: Mapping[str, Any],
    settings: Mapping[str, Any],
    generator: torch.Generator,
    device: torch.device,
) -> list[Any]:
    batch = _integer(dimensions, "batch_size")
    depth = _integer(dimensions, "msa_depth")
    length = _integer(dimensions, "residue_count")
    atoms_per_residue = int(settings.get("atoms_per_residue", 23))
    atom_count = length * atoms_per_residue
    _check_derived(dimensions, "atom_count", atom_count)
    if batch != 1 or depth != 128 or atoms_per_residue != 23:
        raise ValueError("The selected RhoFold RefineNet fixes B=1, M=128, A=23")
    token_mode = str(dimensions.get("token_content", "balanced_bases"))
    if token_mode == "balanced_bases":
        token = torch.arange(batch * depth * length, dtype=torch.int64)
        token = token.reshape(batch, depth, length).remainder(4).add(4)
    elif token_mode == "special_token_mix":
        choices = torch.tensor([0, 2, 3, 4, 5, 6, 7, 8, 16], dtype=torch.int64)
        index = torch.arange(batch * depth * length).reshape(batch, depth, length)
        token = choices[index.remainder(choices.numel())]
        token[:, 0, ::2] = torch.arange(math.ceil(length / 2)).remainder(4).add(4)
    elif token_mode == "seeded_legal":
        token = torch.randint(
            0, 17, (batch, depth, length), generator=generator, dtype=torch.int64
        )
    else:
        raise ValueError(f"Unknown RhoFold token mode {token_mode!r}")
    token[:, 0, 0] = 4
    scale = float(dimensions.get("coordinate_scale_angstrom", 1.0))
    coordinates = _rna_atom_cloud(length, scale).unsqueeze(0)
    geometry = str(dimensions.get("rna_coordinate_geometry", "template_cloud"))
    if geometry in {"bounded_perturbation", "rigidly_transformed"}:
        coordinates += _activation_cpu(
            coordinates.shape, generator=generator, scale=0.025 * scale
        )
    elif geometry != "template_cloud":
        raise ValueError(f"Unknown RhoFold coordinate geometry {geometry!r}")
    rotation = _rotation_cpu(generator=generator)
    coordinates = _rotate(coordinates, rotation)
    coordinates += _translation_cpu(generator=generator, scale=scale)
    return [
        token.to(device=device),
        coordinates.reshape(batch, atom_count, 3).to(device=device),
    ]


def _torchmd_edges(
    systems: int,
    atoms_per_system: int,
    neighbors: int,
    topology: str,
    *,
    generator: torch.Generator,
) -> torch.Tensor:
    edges: list[torch.Tensor] = []
    for system in range(systems):
        if topology == "cyclic_offsets":
            offsets = torch.arange(1, neighbors + 1, dtype=torch.int64)
        elif topology == "seeded_irregular_offsets":
            offsets = torch.randperm(atoms_per_system - 1, generator=generator)[
                :neighbors
            ].add(1)
        else:
            raise ValueError(f"Unknown TorchMD topology {topology!r}")
        destination = torch.arange(atoms_per_system, dtype=torch.int64)
        destination = destination[:, None].expand(-1, neighbors)
        source = (destination + offsets[None, :]).remainder(atoms_per_system)
        source += system * atoms_per_system
        destination = destination + system * atoms_per_system
        edges.append(torch.stack((source.reshape(-1), destination.reshape(-1))))
    return torch.cat(edges, dim=1)


def _torchmd_positions(
    systems: int,
    atoms_per_system: int,
    regime: str,
    *,
    generator: torch.Generator,
) -> torch.Tensor:
    if regime == "short":
        scale = 0.35
    elif regime == "uniform_cutoff_interior":
        scale = 1.25
    elif regime == "near_cutoff":
        scale = 3.5
    else:
        raise ValueError(f"Unknown TorchMD distance regime {regime!r}")
    positions: list[torch.Tensor] = []
    angle = torch.arange(atoms_per_system, dtype=torch.float32)
    angle = angle * (2 * math.pi / atoms_per_system)
    for system in range(systems):
        current = torch.stack(
            (
                scale * torch.cos(angle),
                scale * torch.sin(angle),
                0.18 * scale * torch.arange(atoms_per_system),
            ),
            dim=-1,
        )
        current += _activation_cpu(
            current.shape, generator=generator, scale=0.015 * scale
        )
        current += torch.tensor([10.0 * system, 0.0, 0.0])
        positions.append(current)
    return torch.cat(positions, dim=0)


def _expnormal_rbf(distance: torch.Tensor, channels: int = 64) -> torch.Tensor:
    cutoff_lower = 0.0
    cutoff_upper = 5.0
    start = math.exp(-cutoff_upper + cutoff_lower)
    means = torch.linspace(
        start, 1.0, channels, dtype=distance.dtype, device=distance.device
    )
    beta = (2.0 / channels * (1.0 - start)) ** -2
    cutoff = 0.5 * (torch.cos(distance * math.pi / cutoff_upper) + 1.0)
    cutoff = cutoff * (distance < cutoff_upper)
    expanded = distance.unsqueeze(-1)
    return cutoff.unsqueeze(-1) * torch.exp(
        -beta * (torch.exp(5.0 / cutoff_upper * -expanded) - means) ** 2
    )


def _torchmd_geometry(
    dimensions: Mapping[str, Any],
    *,
    generator: torch.Generator,
    device: torch.device,
) -> tuple[
    int,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    systems = _integer(dimensions, "system_count")
    atoms = _integer(dimensions, "atoms_per_system")
    neighbors = _integer(dimensions, "neighbor_count")
    nodes = systems * atoms
    edges = nodes * neighbors
    _check_derived(dimensions, "node_count", nodes)
    _check_derived(dimensions, "edge_count", edges)
    if neighbors >= atoms:
        raise ValueError("TorchMD neighbor_count must be smaller than atoms_per_system")
    edge_index_cpu = _torchmd_edges(
        systems,
        atoms,
        neighbors,
        str(dimensions.get("graph_topology", "cyclic_offsets")),
        generator=generator,
    )
    positions = _torchmd_positions(
        systems,
        atoms,
        str(dimensions.get("distance_domain", "uniform_cutoff_interior")),
        generator=generator,
    )
    raw = positions[edge_index_cpu[0]] - positions[edge_index_cpu[1]]
    norm = raw.norm(dim=-1).clamp_min(1.0e-12)
    direction = raw / norm.unsqueeze(-1)
    rotation_mode = str(dimensions.get("rotation", "identity"))
    rotation = torch.eye(3, dtype=torch.float32)
    if rotation_mode == "seeded_uniform_so3":
        rotation = _rotation_cpu(generator=generator)
        direction = _rotate(direction, rotation)
    elif rotation_mode != "identity":
        raise ValueError(f"Unknown TorchMD rotation mode {rotation_mode!r}")
    distance = norm.clamp(min=0.2, max=4.5)
    edge_index = edge_index_cpu.to(device=device)
    distance = distance.to(device=device)
    direction = direction.to(device=device)
    rbf = _expnormal_rbf(distance)
    return nodes, edge_index, distance, rbf, direction, rotation


def _torchmd_attention(
    _task_module_path: Path,
    dimensions: Mapping[str, Any],
    _settings: Mapping[str, Any],
    generator: torch.Generator,
    device: torch.device,
) -> list[Any]:
    nodes, edge_index, distance, rbf, direction, rotation = _torchmd_geometry(
        dimensions, generator=generator, device=device
    )
    family = _family(dimensions, "feature_distribution")
    scalar = _activation(
        (nodes, 256), generator=generator, device=device, family=family
    )
    vector_cpu = _activation_cpu(
        (nodes, 3, 256), generator=generator, family=family
    )
    vector_cpu = torch.einsum("ij,njc->nic", rotation, vector_cpu)
    vector = vector_cpu.to(device=device)
    return [scalar, vector, edge_index, distance, rbf, direction]


def _torchmd_neighbor(
    _task_module_path: Path,
    dimensions: Mapping[str, Any],
    _settings: Mapping[str, Any],
    generator: torch.Generator,
    device: torch.device,
) -> list[Any]:
    nodes, edge_index, distance, rbf, _, _ = _torchmd_geometry(
        dimensions, generator=generator, device=device
    )
    atomic_mode = str(dimensions.get("atomic_numbers", "balanced_elements"))
    if atomic_mode == "balanced_elements":
        atomic = torch.arange(nodes, dtype=torch.int64).remainder(9).add(1)
    elif atomic_mode == "seeded_categories":
        atomic = torch.randint(1, 10, (nodes,), generator=generator, dtype=torch.int64)
    else:
        raise ValueError(f"Unknown TorchMD atomic-number mode {atomic_mode!r}")
    features = _activation(
        (nodes, 256),
        generator=generator,
        device=device,
        family=_family(dimensions, "node_feature_distribution"),
    )
    return [atomic.to(device=device), features, edge_index, distance, rbf]


_GENERATORS: dict[
    str,
    Callable[
        [Path, Mapping[str, Any], Mapping[str, Any], torch.Generator, torch.device],
        list[Any],
    ],
] = {
    "diffdock_tensor_product": _diffdock_tensor_product,
    "mace_zbl": _mace_zbl,
    "openfold_attention": _openfold_attention,
    "pocket2mol_attention_edges": _pocket2mol_attention_edges,
    "pocket2mol_message": _pocket2mol_message,
    "pocket2mol_frontier": _pocket2mol_frontier,
    "pocket2mol_position": _pocket2mol_position,
    "proteinmpnn_enc_layer": _proteinmpnn_enc_layer,
    "proteinmpnn_features": _proteinmpnn_features,
    "rfdiffusion_str2str": _rfdiffusion_str2str,
    "conv_se3": _conv_se3,
    "rhodesign_dihedral": _rhodesign_dihedral,
    "rhodesign_gvp_graph": _rhodesign_gvp_graph,
    "rhofold_refinenet": _rhofold_refinenet,
    "torchmd_attention": _torchmd_attention,
    "torchmd_neighbor": _torchmd_neighbor,
}


def generate_specialized(
    kind: str,
    task_module_path: str | Path,
    dimensions: Mapping[str, Any],
    settings: Mapping[str, Any],
    generator: torch.Generator,
    device: torch.device | str,
) -> list[Any] | None:
    """Generate one ordered forward argument list, or ``None`` if unsupported."""

    if kind not in _SUPPORTED_KINDS:
        return None
    generate = _GENERATORS[kind]
    if generator.device.type != "cpu":
        raise ValueError("Specialized Level-2 generation requires a CPU generator")
    return generate(
        Path(task_module_path), dimensions, settings, generator, _device(device)
    )


def _require_inputs(inputs: Sequence[Any], count: int, kind: str) -> None:
    if not isinstance(inputs, (list, tuple)) or len(inputs) != count:
        raise ValueError(f"{kind} requires exactly {count} ordered arguments")


def _require_tensor(
    value: Any,
    name: str,
    *,
    shape: Sequence[int] | None = None,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    if not torch.is_tensor(value):
        raise TypeError(f"{name} must be a tensor")
    if shape is not None and tuple(value.shape) != tuple(shape):
        raise ValueError(f"{name} must have shape {tuple(shape)}, got {tuple(value.shape)}")
    if dtype is not None and value.dtype != dtype:
        raise TypeError(f"{name} must have dtype {dtype}, got {value.dtype}")
    if value.numel() == 0:
        raise ValueError(f"{name} cannot be empty")
    if value.is_floating_point() and not bool(torch.isfinite(value).all()):
        raise ValueError(f"{name} must be finite")
    return value


def _require_edge_index(
    value: Any,
    name: str,
    *,
    nodes: int,
    edges: int,
    no_self: bool = True,
) -> torch.Tensor:
    tensor = _require_tensor(value, name, shape=(2, edges), dtype=torch.int64)
    if int(tensor.min()) < 0 or int(tensor.max()) >= nodes:
        raise ValueError(f"{name} endpoints must lie in [0,{nodes})")
    if no_self and bool((tensor[0] == tensor[1]).any()):
        raise ValueError(f"{name} cannot contain self edges")
    return tensor


def _validate_diffdock(
    inputs: Sequence[Any], dimensions: Mapping[str, Any], _settings: Mapping[str, Any]
) -> None:
    _require_inputs(inputs, 5, "diffdock_tensor_product")
    nl = _integer(dimensions, "ligand_node_count")
    nr = _integer(dimensions, "receptor_node_count")
    counts = [
        _integer(dimensions, "ligand_edge_count"),
        _integer(dimensions, "cross_edge_count"),
        _integer(dimensions, "receptor_edge_count"),
        _integer(dimensions, "cross_edge_count"),
    ]
    nodes = nl + nr
    edges = sum(counts)
    _require_tensor(inputs[0], "node_attr", shape=(nodes, 118), dtype=torch.float32)
    index = _require_edge_index(inputs[1], "edge_index", nodes=nodes, edges=edges)
    attrs = inputs[2]
    if not isinstance(attrs, list) or len(attrs) != 4:
        raise TypeError("edge_attr_groups must be a four-element list")
    for group, count in zip(attrs, counts, strict=True):
        _require_tensor(group, "edge_attr_group", shape=(count, 144), dtype=torch.float32)
    if not torch.equal(attrs[1], attrs[3]):
        raise ValueError("Reverse cross-edge scalar features must equal forward features")
    spherical = _require_tensor(
        inputs[3], "edge_spherical_harmonics", shape=(edges, 9), dtype=torch.float32
    )
    weight = _require_tensor(inputs[4], "edge_weight", shape=(edges, 1), dtype=torch.float32)
    if bool(((weight < 0) | (weight > 1)).any()):
        raise ValueError("DiffDock edge weights must lie in [0,1]")
    offsets = [0]
    for count in counts:
        offsets.append(offsets[-1] + count)
    ligand = index[:, offsets[0] : offsets[1]]
    cross = index[:, offsets[1] : offsets[2]]
    receptor = index[:, offsets[2] : offsets[3]]
    reverse = index[:, offsets[3] : offsets[4]]
    if int(ligand.max()) >= nl:
        raise ValueError("Ligand edges must stay in the ligand partition")
    if int(receptor.min()) < nl:
        raise ValueError("Receptor edges must stay in the receptor partition")
    if int(cross[0].max()) >= nl or int(cross[1].min()) < nl:
        raise ValueError("Forward cross edges must be ligand-to-receptor")
    if not torch.equal(reverse, cross.flip(0)):
        raise ValueError("Reverse cross edges must reverse forward endpoints")
    forward_sh = spherical[offsets[1] : offsets[2]]
    reverse_sh = spherical[offsets[3] : offsets[4]]
    expected_reverse = torch.cat(
        (forward_sh[:, :1], -forward_sh[:, 1:4], forward_sh[:, 4:]), dim=-1
    )
    if not torch.allclose(reverse_sh, expected_reverse, atol=2.0e-5, rtol=2.0e-5):
        raise ValueError("Reverse spherical harmonics violate parity")
    if not torch.equal(weight[offsets[1] : offsets[2]], weight[offsets[3] : offsets[4]]):
        raise ValueError("Cross-edge directions must share cutoff weights")


def _validate_mace_zbl(
    inputs: Sequence[Any], dimensions: Mapping[str, Any], _settings: Mapping[str, Any]
) -> None:
    _require_inputs(inputs, 4, "mace_zbl")
    nodes = _integer(dimensions, "node_count")
    edges = _integer(dimensions, "edge_count")
    distance = _require_tensor(inputs[0], "distance", shape=(edges, 1), dtype=torch.float64)
    if bool((distance <= 0).any()) or bool((distance > 2.0).any()):
        raise ValueError("ZBL distances must lie in (0,2]")
    one_hot = _require_tensor(inputs[1], "node_attrs", shape=(nodes, 2), dtype=torch.float64)
    if not bool(((one_hot == 0) | (one_hot == 1)).all()) or not torch.equal(
        one_hot.sum(dim=-1), torch.ones(nodes, dtype=one_hot.dtype, device=one_hot.device)
    ):
        raise ValueError("MACE node_attrs must be one-hot")
    _require_edge_index(inputs[2], "edge_index", nodes=nodes, edges=edges)
    atomic = _require_tensor(inputs[3], "atomic_numbers", shape=(2,), dtype=torch.int64)
    if not torch.equal(atomic, torch.tensor([1, 6], device=atomic.device)):
        raise ValueError("MACE atomic_numbers must equal [1,6]")


def _validate_openfold(
    inputs: Sequence[Any], dimensions: Mapping[str, Any], settings: Mapping[str, Any]
) -> None:
    _require_inputs(inputs, 11, "openfold_attention")
    depth = _integer(dimensions, "msa_depth")
    residues = _integer(dimensions, "residue_count")
    variant = str(settings["variant"])
    shape = (depth, residues, 256) if variant == "msa_row_pair_bias" else (residues, depth, 256)
    states = _require_tensor(inputs[0], "q_x", shape=shape, dtype=torch.float32)
    _require_tensor(inputs[1], "kv_x", shape=shape, dtype=torch.float32)
    if inputs[0] is not inputs[1] or states.data_ptr() != inputs[1].data_ptr():
        raise ValueError("OpenFold q_x and kv_x must alias exactly")
    if tuple(inputs[3:7]) != (False, False, False, False) or inputs[9] is not False:
        raise ValueError("OpenFold alternative attention kernels must remain disabled")
    if inputs[7] != 1024 or inputs[8] != 4096:
        raise ValueError("OpenFold inactive LMA chunk sizes changed")
    flash_shape = (depth, residues) if variant == "msa_row_pair_bias" else (residues, depth)
    flash = _require_tensor(inputs[10], "flash_mask", shape=flash_shape, dtype=torch.float32)
    if not bool(((flash == 0) | (flash == 1)).all()) or not bool(flash.any(dim=-1).all()):
        raise ValueError("OpenFold flash_mask must be binary and nonempty per row")
    biases = inputs[2]
    expected_bias_count = 2 if variant == "msa_row_pair_bias" else 1
    if not isinstance(biases, list) or len(biases) != expected_bias_count:
        raise ValueError("OpenFold bias-list structure is invalid")
    additive_shape = (depth, 1, 1, residues) if variant == "msa_row_pair_bias" else (residues, 1, 1, depth)
    additive = _require_tensor(
        biases[0], "additive_mask_bias", shape=additive_shape, dtype=torch.float32
    )
    expected = torch.where(
        flash.bool(), torch.zeros_like(flash), torch.full_like(flash, -1.0e9)
    ).reshape(additive_shape)
    if not torch.equal(additive, expected):
        raise ValueError("OpenFold additive bias must be derived from flash_mask")
    if variant == "msa_row_pair_bias":
        _require_tensor(
            biases[1], "pair_bias", shape=(1, 8, residues, residues), dtype=torch.float32
        )


def _validate_pocket_attention(
    inputs: Sequence[Any], dimensions: Mapping[str, Any], settings: Mapping[str, Any]
) -> None:
    _require_inputs(inputs, 6, "pocket2mol_attention_edges")
    nodes = _integer(dimensions, "compose_node_count")
    edges = _integer(dimensions, "edge_count")
    pairs = _integer(dimensions, "attention_pair_count")
    features = inputs[0]
    if not isinstance(features, (list, tuple)) or len(features) != 2:
        raise TypeError("Pocket2Mol edge features must be a scalar/vector pair")
    _require_tensor(features[0], "edge_scalar", shape=(edges, 128), dtype=torch.float32)
    vector = _require_tensor(features[1], "edge_vector", shape=(edges, 32, 3), dtype=torch.float32)
    if vector.stride() != (96, 1, 32):
        raise ValueError("Pocket2Mol edge-vector captured stride was not preserved")
    edge_index = _require_edge_index(inputs[1], "edge_index", nodes=nodes, edges=edges, no_self=False)
    _require_tensor(inputs[2], "pos_compose", shape=(nodes, 3), dtype=torch.float32)
    attention = _require_tensor(inputs[3], "attention_pairs", shape=(2, pairs), dtype=torch.int64)
    if int(attention.min()) < 0 or int(attention.max()) >= edges:
        raise ValueError("Attention edge IDs are out of range")
    triangle = _require_tensor(inputs[4], "triangle_nodes", shape=(2, pairs), dtype=torch.int64)
    if int(triangle.min()) < 0 or int(triangle.max()) >= nodes:
        raise ValueError("Triangle node IDs are out of range")
    if not torch.equal(edge_index[0, attention[0]], edge_index[0, attention[1]]):
        raise ValueError("Each attention relation must stay within one query group")
    if not torch.equal(triangle[0], edge_index[1, attention[0]]) or not torch.equal(
        triangle[1], edge_index[1, attention[1]]
    ):
        raise ValueError("Triangle nodes must be derived from attention edge pairs")
    tri_feat = _require_tensor(inputs[5], "triangle_type", shape=(pairs, 5), dtype=torch.int64)
    if not torch.equal(tri_feat.sum(dim=-1), torch.ones(pairs, dtype=torch.int64, device=tri_feat.device)):
        raise ValueError("Triangle types must be one-hot")
    tri_type = torch.full((pairs,), -1, dtype=torch.int64, device=triangle.device)
    tri_type[triangle[0] == triangle[1]] = 0
    tri_type[(triangle[0] - triangle[1]).abs() == 1] = 1
    categories = torch.tensor(
        settings.get("triangle_types", {}).get("categories", [-1, 0, 1, 2, 3]),
        device=triangle.device,
    )
    expected = (tri_type[:, None] == categories[None]).to(torch.int64)
    if not torch.equal(tri_feat, expected):
        raise ValueError("Triangle one-hot types do not match triangle nodes")


def _validate_pocket_message(
    inputs: Sequence[Any], dimensions: Mapping[str, Any], _settings: Mapping[str, Any]
) -> None:
    _require_inputs(inputs, 5, "pocket2mol_message")
    nodes = _integer(dimensions, "node_count")
    messages = _integer(dimensions, "message_count")
    node, edge = inputs[0], inputs[1]
    if not isinstance(node, list) or len(node) != 2:
        raise TypeError("Pocket2Mol node features must be a two-element list")
    if not isinstance(edge, tuple) or len(edge) != 2:
        raise TypeError("Pocket2Mol edge features must be a two-element tuple")
    _require_tensor(node[0], "node_scalar", shape=(nodes, 256), dtype=torch.float32)
    _require_tensor(node[1], "node_vector", shape=(nodes, 64, 3), dtype=torch.float32)
    _require_tensor(edge[0], "edge_scalar", shape=(messages, 64), dtype=torch.float32)
    edge_vector = _require_tensor(edge[1], "edge_vector", shape=(messages, 64, 3), dtype=torch.float32)
    if edge_vector.stride() != (192, 1, 64):
        raise ValueError("Pocket2Mol message edge-vector stride is invalid")
    index = _require_tensor(inputs[2], "edge_index_node", shape=(messages,), dtype=torch.int64)
    if int(index.min()) < 0 or int(index.max()) >= nodes:
        raise ValueError("Pocket2Mol message node IDs are out of range")
    distance = _require_tensor(inputs[3], "distance", shape=(messages, 1), dtype=torch.float32)
    if bool((distance < 0.2).any()) or bool((distance > 12.0).any()):
        raise ValueError("Pocket2Mol message distances are outside [0.2,12]")
    if inputs[4] is not True:
        raise ValueError("Pocket2Mol MessageModule annealing must be enabled")


def _validate_pocket_subset(
    inputs: Sequence[Any], dimensions: Mapping[str, Any], *, position: bool
) -> None:
    expected_count = 3 if position else 2
    _require_inputs(inputs, expected_count, "pocket2mol_position" if position else "pocket2mol_frontier")
    nodes = _integer(dimensions, "node_count")
    count = _integer(dimensions, "focal_count" if position else "ligand_index_count")
    features = inputs[0]
    if not isinstance(features, list) or len(features) != 2:
        raise TypeError("Pocket2Mol node features must be a two-element list")
    _require_tensor(features[0], "node_scalar", shape=(nodes, 256), dtype=torch.float32)
    _require_tensor(features[1], "node_vector", shape=(nodes, 64, 3), dtype=torch.float32)
    index = _require_tensor(inputs[1], "subset_index", shape=(count,), dtype=torch.int64)
    if int(index.min()) < 0 or int(index.max()) >= nodes or index.unique().numel() != count:
        raise ValueError("Pocket2Mol subset indices must be unique and in range")
    if position:
        coords = _require_tensor(inputs[2], "pos_compose", shape=(nodes, 3), dtype=torch.float32)
        distances = torch.pdist(coords)
        if distances.numel() and float(distances.min()) < 0.1:
            raise ValueError("Pocket2Mol compose coordinates are too close")


def _validate_protein_enc(
    inputs: Sequence[Any], dimensions: Mapping[str, Any], _settings: Mapping[str, Any]
) -> None:
    _require_inputs(inputs, 5, "proteinmpnn_enc_layer")
    batch = _integer(dimensions, "batch_size")
    length = _integer(dimensions, "residue_count")
    neighbors = _integer(dimensions, "neighbor_count")
    _require_tensor(inputs[0], "h_v", shape=(batch, length, 128), dtype=torch.float32)
    _require_tensor(inputs[1], "h_e", shape=(batch, length, neighbors, 128), dtype=torch.float32)
    index = _require_tensor(inputs[2], "e_idx", shape=(batch, length, neighbors), dtype=torch.int64)
    if int(index.min()) < 0 or int(index.max()) >= length:
        raise ValueError("ProteinMPNN neighbor indices are out of range")
    if any(
        row.unique().numel() != neighbors
        for row in index.reshape(-1, neighbors)
    ):
        raise ValueError("ProteinMPNN neighbor rows must contain unique indices")
    mask = _require_tensor(inputs[3], "mask_v", shape=(batch, length), dtype=torch.float32)
    if not bool(((mask == 0) | (mask == 1)).all()) or not bool(mask.bool().any(dim=-1).all()):
        raise ValueError("ProteinMPNN residue masks must be binary and nonempty")
    attend = _require_tensor(inputs[4], "mask_attend", shape=(batch, length, neighbors), dtype=torch.float32)
    gathered = torch.gather(mask, 1, index.reshape(batch, -1)).reshape_as(attend)
    if not torch.equal(attend, mask.unsqueeze(-1) * gathered):
        raise ValueError("ProteinMPNN mask_attend is not linked to mask_v/e_idx")


def _validate_protein_features(
    inputs: Sequence[Any], dimensions: Mapping[str, Any], _settings: Mapping[str, Any]
) -> None:
    _require_inputs(inputs, 4, "proteinmpnn_features")
    batch = _integer(dimensions, "batch_size")
    length = _integer(dimensions, "residue_count")
    coords = _require_tensor(inputs[0], "backbone", shape=(batch, length, 4, 3), dtype=torch.float32)
    mask = _require_tensor(inputs[1], "mask", shape=(batch, length), dtype=torch.float32)
    residue = _require_tensor(inputs[2], "residue_idx", shape=(batch, length), dtype=torch.int64)
    chain = _require_tensor(inputs[3], "chain_labels", shape=(batch, length), dtype=torch.int64)
    if not bool(((mask == 0) | (mask == 1)).all()):
        raise ValueError("ProteinMPNN mask must be binary")
    if bool((residue[:, 1:] <= residue[:, :-1]).any()):
        raise ValueError("ProteinMPNN residue indices must increase strictly")
    for item in range(batch):
        for label in chain[item].unique():
            selected = chain[item] == label
            if int((selected & mask[item].bool()).sum()) < 2:
                raise ValueError("Every represented chain needs two valid residues")
    b_vec = coords[:, :, 1] - coords[:, :, 0]
    c_vec = coords[:, :, 2] - coords[:, :, 1]
    if bool((b_vec.norm(dim=-1) < 0.1).any()) or bool(
        (torch.cross(b_vec, c_vec, dim=-1).norm(dim=-1) < 0.01).any()
    ):
        raise ValueError("ProteinMPNN backbone frames are degenerate")


def _validate_rfdiffusion(
    inputs: Sequence[Any], dimensions: Mapping[str, Any], _settings: Mapping[str, Any]
) -> None:
    _require_inputs(inputs, 8, "rfdiffusion_str2str")
    length = _integer(dimensions, "residue_count")
    _require_tensor(inputs[0], "msa", shape=(1, 8, length, 64), dtype=torch.float32)
    _require_tensor(inputs[1], "pair", shape=(1, length, length, 128), dtype=torch.float32)
    rotation = _require_tensor(inputs[2], "R_in", shape=(1, length, 3, 3), dtype=torch.float32)
    translation = _require_tensor(inputs[3], "T_in", shape=(1, length, 3), dtype=torch.float32)
    xyz = _require_tensor(inputs[4], "xyz", shape=(1, length, 3, 3), dtype=torch.float32)
    _require_tensor(inputs[5], "state", shape=(1, length, 8), dtype=torch.float32)
    index = _require_tensor(inputs[6], "idx", shape=(1, length), dtype=torch.int64)
    motif = _require_tensor(inputs[7], "motif_mask", shape=(length,), dtype=torch.bool)
    identity = torch.eye(3, dtype=rotation.dtype, device=rotation.device)
    if not torch.allclose(rotation.transpose(-1, -2) @ rotation, identity, atol=2e-5, rtol=2e-5):
        raise ValueError("RFdiffusion R_in must be orthonormal")
    if not torch.allclose(
        torch.linalg.det(rotation), torch.ones((1, length), device=rotation.device), atol=2e-5, rtol=2e-5
    ):
        raise ValueError("RFdiffusion R_in must be proper rotations")
    if not torch.allclose(xyz[:, :, 1], translation, atol=1e-5, rtol=1e-5):
        raise ValueError("RFdiffusion CA coordinates must equal T_in")
    if bool((index[:, 1:] <= index[:, :-1]).any()) or bool(motif.all()):
        raise ValueError("RFdiffusion index/motif constraints failed")


def _iter_tensors(value: Any):
    if torch.is_tensor(value):
        yield value
    elif isinstance(value, Mapping):
        for item in value.values():
            yield from _iter_tensors(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _iter_tensors(item)


def _validate_conv_se3(
    inputs: Sequence[Any], dimensions: Mapping[str, Any], settings: Mapping[str, Any]
) -> None:
    _require_inputs(inputs, 4, "conv_se3")
    nodes = _integer(dimensions, "node_count")
    edges = nodes * (nodes - 1)
    node, edge, graph, basis = inputs
    if not isinstance(node, Mapping) or not isinstance(edge, Mapping) or not isinstance(basis, Mapping):
        raise TypeError("ConvSE3 features and basis must be mappings")
    for degree, channels in settings["node_channels"].items():
        degree = int(degree)
        _require_tensor(
            node[str(degree)],
            f"node_features[{degree}]",
            shape=(nodes, int(channels), 2 * degree + 1),
            dtype=torch.float32,
        )
    _require_tensor(
        edge["0"],
        "edge_features[0]",
        shape=(edges, int(settings["edge_channels"]), 1),
        dtype=torch.float32,
    )
    if type(graph).__name__ != "DGLGraph" or graph.num_nodes() != nodes or graph.num_edges() != edges:
        raise TypeError("ConvSE3 graph must be a complete directed DGLGraph")
    source, target = graph.edges(order="eid")
    if bool((source == target).any()):
        raise ValueError("ConvSE3 graph cannot contain self edges")
    relative = _require_tensor(
        graph.edata["rel_pos"], "graph.rel_pos", shape=(edges, 3), dtype=torch.float32
    )
    if bool((relative.norm(dim=-1) <= 1e-6).any()):
        raise ValueError("ConvSE3 relative positions must be nonzero")
    required = settings.get("basis", {}).get("required_keys", [])
    missing = [key for key in required if key not in basis]
    if missing:
        raise ValueError(f"ConvSE3 basis lacks required keys {missing}")
    tensors = list(_iter_tensors(basis))
    if not tensors or any(
        tensor.is_floating_point() and not bool(torch.isfinite(tensor).all())
        for tensor in tensors
    ):
        raise ValueError("ConvSE3 basis must contain finite tensors")


def _validate_rho_dihedral(
    inputs: Sequence[Any], dimensions: Mapping[str, Any], settings: Mapping[str, Any]
) -> None:
    _require_inputs(inputs, 1, "rhodesign_dihedral")
    batch = _integer(dimensions, "batch_size")
    length = _integer(dimensions, "residue_count")
    coords = _require_tensor(inputs[0], "adjunct_coords", shape=(batch, length, 8, 3), dtype=torch.float32)
    minimum_bond = float(settings.get("minimum_bond_norm", 0.1))
    minimum_plane = float(settings.get("minimum_plane_normal_norm", 0.01))
    for subset in settings.get("dihedral_subsets", [[0, 1, 2, 3], [2, 1, 0, 4], [0, 4, 5, 6]]):
        selected = coords[:, :, subset]
        first = selected[:, :, 1] - selected[:, :, 0]
        second = selected[:, :, 2] - selected[:, :, 1]
        third = selected[:, :, 3] - selected[:, :, 2]
        if bool((first.norm(dim=-1) < minimum_bond).any()) or bool(
            (second.norm(dim=-1) < minimum_bond).any()
        ) or bool((third.norm(dim=-1) < minimum_bond).any()):
            raise ValueError("RhoDesign dihedral bonds are degenerate")
        if bool((torch.cross(first, second, dim=-1).norm(dim=-1) < minimum_plane).any()) or bool(
            (torch.cross(second, third, dim=-1).norm(dim=-1) < minimum_plane).any()
        ):
            raise ValueError("RhoDesign dihedral planes are degenerate")


def _validate_rho_gvp(
    inputs: Sequence[Any], dimensions: Mapping[str, Any], _settings: Mapping[str, Any]
) -> None:
    _require_inputs(inputs, 4, "rhodesign_gvp_graph")
    batch = _integer(dimensions, "batch_size")
    length = _integer(dimensions, "residue_count")
    coords = _require_tensor(inputs[0], "coords", shape=(batch, length, 3, 3), dtype=torch.float32)
    coord_mask = _require_tensor(inputs[1], "coord_mask", shape=(batch, length), dtype=torch.bool)
    padding = _require_tensor(inputs[2], "padding_mask", shape=(batch, length), dtype=torch.bool)
    confidence = _require_tensor(inputs[3], "confidence", shape=(batch, length), dtype=torch.float32)
    if bool((coord_mask & padding).any()) or not bool((coord_mask.sum(dim=-1) >= 2).all()):
        raise ValueError("RhoDesign coordinate/padding masks are inconsistent")
    if bool(((confidence < 0) | (confidence > 1)).any()):
        raise ValueError("RhoDesign confidence must lie in [0,1]")
    valid = coord_mask.unsqueeze(-1).unsqueeze(-1)
    n_to_ca = (coords[:, :, 1] - coords[:, :, 0]).norm(dim=-1)
    ca_to_c = (coords[:, :, 2] - coords[:, :, 1]).norm(dim=-1)
    if bool(((n_to_ca < 0.1) & coord_mask).any()) or bool(((ca_to_c < 0.1) & coord_mask).any()):
        raise ValueError("RhoDesign valid backbone coordinates are degenerate")
    del valid


def _validate_rhofold(
    inputs: Sequence[Any], dimensions: Mapping[str, Any], settings: Mapping[str, Any]
) -> None:
    _require_inputs(inputs, 2, "rhofold_refinenet")
    length = _integer(dimensions, "residue_count")
    atoms = length * int(settings.get("atoms_per_residue", 23))
    token = _require_tensor(inputs[0], "tokens", shape=(1, 128, length), dtype=torch.int64)
    coords = _require_tensor(inputs[1], "coordinates", shape=(1, atoms, 3), dtype=torch.float32)
    if int(token.min()) < 0 or int(token.max()) >= int(settings.get("vocab_size", 17)):
        raise ValueError("RhoFold tokens are outside the RNA alphabet")
    if bool((token[:, 0] == int(settings.get("padding_idx", 1))).all()):
        raise ValueError("RhoFold active MSA row cannot be all padding")
    reshaped = coords.reshape(1, length, 23, 3)
    if bool((torch.pdist(reshaped[0, 0]).min() < 1e-3)):
        raise ValueError("RhoFold per-residue atom cloud is degenerate")


def _validate_torchmd_common(
    inputs: Sequence[Any], dimensions: Mapping[str, Any], *, attention: bool
) -> None:
    systems = _integer(dimensions, "system_count")
    atoms = _integer(dimensions, "atoms_per_system")
    neighbors = _integer(dimensions, "neighbor_count")
    nodes = systems * atoms
    edges = nodes * neighbors
    edge_index_position = 2
    distance_position = 3
    rbf_position = 4
    index = _require_edge_index(
        inputs[edge_index_position], "edge_index", nodes=nodes, edges=edges
    )
    if not torch.equal(index[0].div(atoms, rounding_mode="floor"), index[1].div(atoms, rounding_mode="floor")):
        raise ValueError("TorchMD edges cannot cross molecular systems")
    destination_counts = torch.bincount(index[1], minlength=nodes)
    if not torch.equal(destination_counts, torch.full_like(destination_counts, neighbors)):
        raise ValueError("TorchMD graph must have fixed destination degree")
    distance = _require_tensor(
        inputs[distance_position], "edge_distance", shape=(edges,), dtype=torch.float32
    )
    if bool((distance < 0.2).any()) or bool((distance > 4.5).any()):
        raise ValueError("TorchMD distances must lie in [0.2,4.5]")
    rbf = _require_tensor(
        inputs[rbf_position], "edge_rbf", shape=(edges, 64), dtype=torch.float32
    )
    expected = _expnormal_rbf(distance)
    if not torch.allclose(rbf, expected, atol=1e-6, rtol=1e-6):
        raise ValueError("TorchMD RBF features are not derived from edge distances")
    if attention:
        _require_tensor(inputs[0], "scalar_node_features", shape=(nodes, 256), dtype=torch.float32)
        _require_tensor(inputs[1], "vector_node_features", shape=(nodes, 3, 256), dtype=torch.float32)
        direction = _require_tensor(inputs[5], "edge_direction", shape=(edges, 3), dtype=torch.float32)
        if not torch.allclose(
            direction.norm(dim=-1), torch.ones(edges, device=direction.device), atol=2e-5, rtol=2e-5
        ):
            raise ValueError("TorchMD edge directions must be unit vectors")
    else:
        atomic = _require_tensor(inputs[0], "atomic_numbers", shape=(nodes,), dtype=torch.int64)
        if int(atomic.min()) < 1 or int(atomic.max()) > 9:
            raise ValueError("TorchMD atomic numbers must lie in [1,9]")
        _require_tensor(inputs[1], "node_features", shape=(nodes, 256), dtype=torch.float32)


def _validate_torchmd_attention(
    inputs: Sequence[Any], dimensions: Mapping[str, Any], _settings: Mapping[str, Any]
) -> None:
    _require_inputs(inputs, 6, "torchmd_attention")
    _validate_torchmd_common(inputs, dimensions, attention=True)


def _validate_torchmd_neighbor(
    inputs: Sequence[Any], dimensions: Mapping[str, Any], _settings: Mapping[str, Any]
) -> None:
    _require_inputs(inputs, 5, "torchmd_neighbor")
    _validate_torchmd_common(inputs, dimensions, attention=False)


_VALIDATORS: dict[
    str, Callable[[Sequence[Any], Mapping[str, Any], Mapping[str, Any]], None]
] = {
    "diffdock_tensor_product": _validate_diffdock,
    "mace_zbl": _validate_mace_zbl,
    "openfold_attention": _validate_openfold,
    "pocket2mol_attention_edges": _validate_pocket_attention,
    "pocket2mol_message": _validate_pocket_message,
    "pocket2mol_frontier": lambda inputs, dimensions, settings: _validate_pocket_subset(
        inputs, dimensions, position=False
    ),
    "pocket2mol_position": lambda inputs, dimensions, settings: _validate_pocket_subset(
        inputs, dimensions, position=True
    ),
    "proteinmpnn_enc_layer": _validate_protein_enc,
    "proteinmpnn_features": _validate_protein_features,
    "rfdiffusion_str2str": _validate_rfdiffusion,
    "conv_se3": _validate_conv_se3,
    "rhodesign_dihedral": _validate_rho_dihedral,
    "rhodesign_gvp_graph": _validate_rho_gvp,
    "rhofold_refinenet": _validate_rhofold,
    "torchmd_attention": _validate_torchmd_attention,
    "torchmd_neighbor": _validate_torchmd_neighbor,
}


def validate_specialized(
    kind: str,
    inputs: Sequence[Any],
    dimensions: Mapping[str, Any],
    settings: Mapping[str, Any],
) -> bool:
    """Validate specialized cross-field invariants.

    Returns ``False`` for unsupported kinds and ``True`` after successful
    validation.  Contract violations raise a descriptive exception.
    """

    if kind not in _SUPPORTED_KINDS:
        return False
    validate = _VALIDATORS[kind]
    validate(inputs, dimensions, settings)
    return True


__all__ = ["generate_specialized", "validate_specialized"]
