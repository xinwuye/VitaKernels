"""Specialized deterministic input generation for Level-2 tasks 001--027.

The generic Level-2 generator handles independent declarative leaves.  The
families in this module additionally enforce source-defined relationships
between leaves, such as shared Q/K/V storage, exact ALiBi values, linked
pooling axes, and categorical graph fields with different vocabularies.

All random samples are drawn with the caller-provided CPU generator before
being transferred to ``device``.  The module deliberately has no dependency
on the immutable task modules or on the generic Level-2 generator, so it can
be dispatched from that generator without creating an import cycle.
"""

from __future__ import annotations

import ast
import math
from collections.abc import Mapping, Sequence
from typing import Any

import torch

_SUPPORTED_KINDS = frozenset(
    {
        "t5_reused_position_bias",
        "dnabert_alibi",
        "esm_self_attention",
        "positive_count_matrix",
        "signed_graph_edges",
        "softmax_pool_linked_length",
        "sequence_to_pair_linked_pool",
        "molebert_edge_attributes",
        "scmvp_decoder",
    }
)

_DTYPES = {
    "bool": torch.bool,
    "int64": torch.int64,
    "float32": torch.float32,
}


def _require_cpu_generator(generator: torch.Generator) -> None:
    if not isinstance(generator, torch.Generator):
        raise TypeError("generator must be a torch.Generator")
    if torch.device(generator.device).type != "cpu":
        raise ValueError("Level-2 specialized generators require a CPU generator")


def _configuration(
    recipes_or_settings: Any,
) -> tuple[list[Mapping[str, Any]], dict[str, Any]]:
    """Accept a recipe sequence, full generator settings, or (recipes, settings)."""

    if isinstance(recipes_or_settings, Mapping):
        outer = dict(recipes_or_settings)
        nested = outer.get("settings")
        settings = dict(nested) if isinstance(nested, Mapping) else dict(outer)
        recipes = outer.get("arguments", outer.get("recipes"))
        if recipes is None and isinstance(nested, Mapping):
            recipes = nested.get("arguments", nested.get("recipes"))
    elif (
        isinstance(recipes_or_settings, tuple)
        and len(recipes_or_settings) == 2
        and isinstance(recipes_or_settings[1], Mapping)
    ):
        recipes, raw_settings = recipes_or_settings
        settings = dict(raw_settings)
    else:
        recipes = recipes_or_settings
        settings = {}

    if recipes is None:
        return [], settings
    if isinstance(recipes, (str, bytes)) or not isinstance(recipes, Sequence):
        raise TypeError("specialized generator recipes must be a sequence")
    normalized = list(recipes)
    if not all(isinstance(recipe, Mapping) for recipe in normalized):
        raise TypeError("every specialized generator recipe must be a mapping")
    return normalized, settings


def _integer_dimension(dimensions: Mapping[str, Any], name: str) -> int:
    try:
        value = dimensions[name]
    except KeyError as error:
        raise KeyError(f"Missing specialized-generator dimension {name!r}") from error
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"Dimension {name!r} must be an integer, got {value!r}")
    if value <= 0:
        raise ValueError(f"Dimension {name!r} must be positive, got {value}")
    return value


def _resolve(value: Any, dimensions: Mapping[str, Any]) -> Any:
    if isinstance(value, str) and value.startswith("$"):
        return dimensions[value[1:]]
    if isinstance(value, Mapping) and set(value) == {"control"}:
        return dimensions[str(value["control"])]
    return value


_ALLOWED_BINARY_OPERATORS = {
    ast.Add: lambda left, right: left + right,
    ast.Sub: lambda left, right: left - right,
    ast.Mult: lambda left, right: left * right,
    ast.FloorDiv: lambda left, right: left // right,
}


def _integer_expression(value: Any, dimensions: Mapping[str, Any]) -> int:
    value = _resolve(value, dimensions)
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if not isinstance(value, str):
        raise TypeError(f"Expected an integer expression, got {value!r}")
    node = ast.parse(value, mode="eval").body

    def evaluate(part: ast.expr) -> int:
        if isinstance(part, ast.Constant) and isinstance(part.value, int):
            return int(part.value)
        if isinstance(part, ast.Name):
            return _integer_dimension(dimensions, part.id)
        if isinstance(part, ast.BinOp) and type(part.op) in _ALLOWED_BINARY_OPERATORS:
            result = _ALLOWED_BINARY_OPERATORS[type(part.op)](
                evaluate(part.left), evaluate(part.right)
            )
            if not isinstance(result, int):
                raise ValueError(f"Expression {value!r} did not produce an integer")
            return result
        raise ValueError(f"Unsupported integer expression {value!r}")

    return evaluate(node)


def _shape(recipe: Mapping[str, Any], dimensions: Mapping[str, Any]) -> tuple[int, ...]:
    try:
        parts = recipe["shape"]
    except KeyError as error:
        raise KeyError("Tensor recipe is missing shape") from error
    shape = tuple(_integer_expression(part, dimensions) for part in parts)
    if any(size <= 0 for size in shape):
        raise ValueError(f"Specialized generators do not admit empty shapes: {shape}")
    return shape


def _dtype(recipe: Mapping[str, Any]) -> torch.dtype:
    name = str(recipe.get("dtype", "float32"))
    try:
        return _DTYPES[name]
    except KeyError as error:
        raise ValueError(f"Unsupported specialized-generator dtype {name!r}") from error


def _activation_cpu(
    shape: tuple[int, ...],
    *,
    dtype: torch.dtype,
    family: str,
    scale: float,
    generator: torch.Generator,
) -> torch.Tensor:
    if not dtype.is_floating_point:
        raise TypeError("Activation recipes require a floating-point dtype")
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError(f"Activation scale must be finite and positive, got {scale}")
    if family == "normal":
        value = torch.randn(shape, dtype=dtype, generator=generator, device="cpu")
    elif family == "uniform":
        value = torch.rand(shape, dtype=dtype, generator=generator, device="cpu")
        value = value.mul(2.0).sub(1.0).mul(math.sqrt(3.0))
    elif family == "laplace":
        value = torch.rand(shape, dtype=dtype, generator=generator, device="cpu")
        centered = value.sub(0.5).clamp(-0.499999, 0.499999)
        value = -torch.sign(centered) * torch.log1p(-2.0 * centered.abs())
        value = value.div(math.sqrt(2.0))
    else:
        raise ValueError(f"Unsupported activation family {family!r}")
    return value.mul(scale)


def _activation_from_recipe_cpu(
    recipe: Mapping[str, Any],
    dimensions: Mapping[str, Any],
    generator: torch.Generator,
) -> torch.Tensor:
    return _activation_cpu(
        _shape(recipe, dimensions),
        dtype=_dtype(recipe),
        family=str(dimensions.get("input_distribution", "normal")),
        scale=float(dimensions.get("input_scale", recipe.get("scale", 1.0))),
        generator=generator,
    )


def _to_device(value: torch.Tensor, device: torch.device | str) -> torch.Tensor:
    return value.to(device=torch.device(device))


def _causal_mask_cpu(
    batch_size: int,
    query_length: int,
    *,
    dtype: torch.dtype,
    masked_value: float,
) -> torch.Tensor:
    positions = torch.arange(query_length, device="cpu")
    allowed = positions[None, :] <= positions[:, None]
    mask = torch.zeros((query_length, query_length), dtype=dtype, device="cpu")
    mask.masked_fill_(~allowed, masked_value)
    return mask[None, None].expand(batch_size, 1, -1, -1).clone()


def _right_padding_count(length: int, density: float) -> int:
    if not math.isfinite(density) or not 0.0 <= density < 1.0:
        raise ValueError(f"Padding density must lie in [0, 1), got {density}")
    return length - max(1, length - round(length * density))


def _right_padding_additive_mask_cpu(
    batch_size: int,
    length: int,
    *,
    density: float,
    dtype: torch.dtype,
    masked_value: float,
) -> torch.Tensor:
    masked = _right_padding_count(length, density)
    value = torch.zeros((batch_size, 1, 1, length), dtype=dtype, device="cpu")
    if masked:
        value[..., length - masked :] = masked_value
    return value


def _padding_density(mode: Any) -> float:
    if mode is None or mode == "none":
        return 0.0
    if isinstance(mode, (float, int)) and not isinstance(mode, bool):
        return float(mode)
    if (
        isinstance(mode, str)
        and mode.startswith("right_padding_")
        and mode.endswith("_percent")
    ):
        percentage = mode[len("right_padding_") : -len("_percent")]
        return float(percentage) / 100.0
    raise ValueError(f"Unsupported ESM padding mode {mode!r}")


def _right_padding_bool_mask_cpu(
    batch_size: int, length: int, mode: Any
) -> torch.Tensor | None:
    if mode is None or mode == "none":
        return None
    density = _padding_density(mode)
    masked = _right_padding_count(length, density)
    value = torch.zeros((batch_size, length), dtype=torch.bool, device="cpu")
    if masked:
        value[:, length - masked :] = True
    return value


def _alibi_slopes(num_heads: int) -> list[float]:
    def power_of_two_slopes(count: int) -> list[float]:
        start = 2 ** (-(2 ** -(math.log2(count) - 3)))
        return [start * start**index for index in range(count)]

    if math.log2(num_heads).is_integer():
        return power_of_two_slopes(num_heads)
    closest_power = 2 ** math.floor(math.log2(num_heads))
    first = power_of_two_slopes(closest_power)
    second = _alibi_slopes(2 * closest_power)[0::2][: num_heads - closest_power]
    return first + second


def _alibi_cpu(num_heads: int, sequence_length: int) -> torch.Tensor:
    context = torch.arange(sequence_length, device="cpu")[:, None]
    memory = torch.arange(sequence_length, device="cpu")[None, :]
    relative = (memory - context).abs().unsqueeze(0).expand(num_heads, -1, -1)
    slopes = torch.tensor(_alibi_slopes(num_heads), dtype=torch.float32, device="cpu")
    return (slopes[:, None, None] * -relative).unsqueeze(0)


def _edge_index_cpu(
    node_count: int,
    edge_count: int,
    topology: str,
    generator: torch.Generator,
) -> torch.Tensor:
    if node_count < 2:
        raise ValueError("A self-edge-free graph requires at least two nodes")
    if topology == "offset_cycle":
        source = torch.arange(edge_count, dtype=torch.int64) % node_count
        hop = torch.arange(edge_count, dtype=torch.int64) // node_count + 1
        target = (source + hop) % node_count
        if bool((source == target).any()):
            raise ValueError(
                "offset_cycle requested enough edges to wrap a hop onto itself"
            )
    elif topology == "random":
        source = torch.randint(
            0, node_count, (edge_count,), dtype=torch.int64, generator=generator
        )
        target = torch.randint(
            0, node_count, (edge_count,), dtype=torch.int64, generator=generator
        )
        target = torch.where(target == source, (target + 1) % node_count, target)
    elif topology == "bidirectional_chain":
        forward_source = torch.arange(node_count - 1, dtype=torch.int64)
        forward_target = forward_source + 1
        base = torch.cat(
            (
                torch.stack((forward_source, forward_target)),
                torch.stack((forward_target, forward_source)),
            ),
            dim=1,
        )
        repeats = math.ceil(edge_count / base.shape[1])
        return base.repeat(1, repeats)[:, :edge_count]
    else:
        raise ValueError(f"Unsupported graph topology {topology!r}")
    return torch.stack((source, target))


def _source_strided_activation_cpu(
    recipe: Mapping[str, Any],
    dimensions: Mapping[str, Any],
    generator: torch.Generator,
) -> torch.Tensor:
    shape = _shape(recipe, dimensions)
    try:
        stride_parts = recipe["stride"]
    except KeyError as error:
        raise KeyError("Source-strided recipe is missing stride") from error
    stride = tuple(_integer_expression(part, dimensions) for part in stride_parts)
    sampled = _activation_from_recipe_cpu(recipe, dimensions, generator)
    value = torch.empty_strided(shape, stride, dtype=sampled.dtype, device="cpu")
    value.copy_(sampled)
    return value


def _generate_t5(
    dimensions: Mapping[str, Any],
    recipes: Sequence[Mapping[str, Any]],
    generator: torch.Generator,
    device: torch.device | str,
) -> list[Any]:
    if len(recipes) != 4:
        raise ValueError("t5_reused_position_bias requires four argument recipes")
    batch = _integer_dimension(dimensions, "batch_size")
    query_length = _integer_dimension(dimensions, "query_length")
    num_heads = _integer_dimension(dimensions, "num_heads")
    hidden = _activation_from_recipe_cpu(recipes[0], dimensions, generator)
    mask_recipe = recipes[1]
    mask_distribution = str(mask_recipe.get("distribution", "zeros"))
    masked_value = float(mask_recipe.get("masked_value", -1.0e9))
    if mask_distribution == "causal_additive_mask":
        mask = _causal_mask_cpu(
            batch,
            query_length,
            dtype=_dtype(mask_recipe),
            masked_value=masked_value,
        )
        causal = mask.expand(batch, num_heads, query_length, query_length)
    elif mask_distribution == "zeros":
        mask = torch.zeros(
            _shape(mask_recipe, dimensions), dtype=_dtype(mask_recipe), device="cpu"
        )
        causal = None
    else:
        raise ValueError(
            "Reused T5 position bias supports causal or all-valid mask recipes"
        )
    bias_recipe = recipes[3]
    bias = torch.randn(
        _shape(bias_recipe, dimensions),
        dtype=_dtype(bias_recipe),
        generator=generator,
        device="cpu",
    ).mul(float(bias_recipe.get("scale", 0.02)))
    if causal is not None:
        bias = bias + causal
    return [
        _to_device(hidden, device),
        _to_device(mask, device),
        None,
        _to_device(bias, device),
    ]


def _generate_dnabert(
    dimensions: Mapping[str, Any],
    recipes: Sequence[Mapping[str, Any]],
    generator: torch.Generator,
    device: torch.device | str,
) -> list[Any]:
    if len(recipes) != 3:
        raise ValueError("dnabert_alibi requires three argument recipes")
    batch = _integer_dimension(dimensions, "batch_size")
    length = _integer_dimension(dimensions, "sequence_length")
    heads = _integer_dimension(dimensions, "num_heads")
    hidden = _activation_from_recipe_cpu(recipes[0], dimensions, generator)
    mask_recipe = recipes[1]
    mask = _right_padding_additive_mask_cpu(
        batch,
        length,
        density=float(dimensions.get("mask_density", 0.0)),
        dtype=_dtype(mask_recipe),
        masked_value=float(mask_recipe.get("masked_value", -10000.0)),
    )
    return [
        _to_device(hidden, device),
        _to_device(mask, device),
        _to_device(_alibi_cpu(heads, length), device),
    ]


def _generate_esm(
    dimensions: Mapping[str, Any],
    recipes: Sequence[Mapping[str, Any]],
    settings: Mapping[str, Any],
    generator: torch.Generator,
    device: torch.device | str,
) -> list[Any]:
    if len(recipes) != 6:
        raise ValueError("esm_self_attention requires six argument recipes")
    key_cpu = _activation_from_recipe_cpu(recipes[0], dimensions, generator)
    key = _to_device(key_cpu, device)
    mask_cpu = _right_padding_bool_mask_cpu(
        _integer_dimension(dimensions, "batch_size"),
        _integer_dimension(dimensions, "sequence_length"),
        dimensions.get("padding_mode", "none"),
    )
    mask = None if mask_cpu is None else _to_device(mask_cpu, device)
    return [
        key,
        mask,
        bool(settings.get("need_head_weights", False)),
        bool(settings.get("need_weights", True)),
        key,
        key,
    ]


def _generate_positive_counts(
    dimensions: Mapping[str, Any],
    recipes: Sequence[Mapping[str, Any]],
    generator: torch.Generator,
    device: torch.device | str,
) -> list[Any]:
    if len(recipes) != 2:
        raise ValueError("positive_count_matrix requires two argument recipes")
    shape = _shape(recipes[0], dimensions)
    rate = float(
        dimensions.get("count_rate", _resolve(recipes[0].get("rate", 2.0), dimensions))
    )
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError(f"Poisson count_rate must be finite and positive, got {rate}")
    counts = torch.poisson(
        torch.full(shape, rate, dtype=torch.float32, device="cpu"),
        generator=generator,
    )
    zero_rows = counts.sum(dim=1) == 0
    if bool(zero_rows.any()):
        counts[zero_rows, 0] = 1.0
    return [_to_device(counts, device), None]


def _generate_signed_graph(
    dimensions: Mapping[str, Any],
    recipes: Sequence[Mapping[str, Any]],
    generator: torch.Generator,
    device: torch.device | str,
) -> list[Any]:
    if len(recipes) != 3:
        raise ValueError("signed_graph_edges requires three argument recipes")
    nodes = _integer_dimension(dimensions, "node_count")
    edges = _integer_dimension(dimensions, "edge_count")
    topology = str(dimensions.get("graph_topology", "offset_cycle"))
    features = _activation_from_recipe_cpu(recipes[0], dimensions, generator)
    edge_index = _edge_index_cpu(nodes, edges, topology, generator)
    probability = float(recipes[2].get("probability", 0.5))
    draws = torch.rand((edges,), generator=generator, device="cpu") < probability
    edge_sign = draws.to(torch.float32).mul(2.0).sub(1.0)
    return [
        _to_device(features, device),
        _to_device(edge_index, device),
        _to_device(edge_sign, device),
    ]


def _generate_softmax_pool(
    dimensions: Mapping[str, Any],
    recipes: Sequence[Mapping[str, Any]],
    generator: torch.Generator,
    device: torch.device | str,
) -> list[Any]:
    if len(recipes) != 1:
        raise ValueError("softmax_pool_linked_length requires one argument recipe")
    length = _integer_dimension(dimensions, "sequence_length")
    pool_size = _integer_dimension(dimensions, "pool_size")
    if length % pool_size:
        raise ValueError(
            "SoftmaxPooling1D sequence_length must be divisible by pool_size"
        )
    if (
        "pooled_length" in dimensions
        and dimensions["pooled_length"] != length // pool_size
    ):
        raise ValueError("pooled_length must equal sequence_length / pool_size")
    value = _activation_from_recipe_cpu(recipes[0], dimensions, generator).contiguous()
    return [_to_device(value, device)]


def _generate_sequence_to_pair(
    dimensions: Mapping[str, Any],
    recipes: Sequence[Mapping[str, Any]],
    generator: torch.Generator,
    device: torch.device | str,
) -> list[Any]:
    if len(recipes) != 1:
        raise ValueError("sequence_to_pair_linked_pool requires one argument recipe")
    length = _integer_dimension(dimensions, "sequence_length")
    pool_size = _integer_dimension(dimensions, "pool_size")
    if length % pool_size:
        raise ValueError(
            "SequenceToPair sequence_length must be divisible by pool_size"
        )
    if (
        "pooled_length" in dimensions
        and dimensions["pooled_length"] != length // pool_size
    ):
        raise ValueError("pooled_length must equal sequence_length / pool_size")
    value = _source_strided_activation_cpu(recipes[0], dimensions, generator)
    return [_to_device(value, device)]


def _generate_molebert(
    dimensions: Mapping[str, Any],
    recipes: Sequence[Mapping[str, Any]],
    generator: torch.Generator,
    device: torch.device | str,
) -> list[Any]:
    if len(recipes) != 3:
        raise ValueError("molebert_edge_attributes requires three argument recipes")
    nodes = _integer_dimension(dimensions, "node_count")
    edges = _integer_dimension(dimensions, "edge_count")
    topology = str(dimensions.get("graph_topology", "offset_cycle"))
    features = _activation_from_recipe_cpu(recipes[0], dimensions, generator)
    edge_index = _edge_index_cpu(nodes, edges, topology, generator)
    bond_types = torch.randint(
        0,
        _integer_dimension(dimensions, "bond_type_count"),
        (edges,),
        dtype=torch.int64,
        generator=generator,
        device="cpu",
    )
    bond_directions = torch.randint(
        0,
        _integer_dimension(dimensions, "bond_direction_count"),
        (edges,),
        dtype=torch.int64,
        generator=generator,
        device="cpu",
    )
    edge_attr = torch.stack((bond_types, bond_directions), dim=1)
    return [
        _to_device(features, device),
        _to_device(edge_index, device),
        _to_device(edge_attr, device),
    ]


def _generate_scmvp(
    dimensions: Mapping[str, Any],
    recipes: Sequence[Mapping[str, Any]],
    generator: torch.Generator,
    device: torch.device | str,
) -> list[Any]:
    if len(recipes) != 6:
        raise ValueError("scmvp_decoder requires six argument recipes")
    z = _activation_from_recipe_cpu(recipes[0], dimensions, generator)
    z_c = _activation_from_recipe_cpu(recipes[1], dimensions, generator)
    category = torch.zeros(
        _shape(recipes[2], dimensions), dtype=torch.int64, device="cpu"
    )
    gamma = torch.rand(
        _shape(recipes[3], dimensions),
        dtype=torch.float32,
        generator=generator,
        device="cpu",
    ).add_(torch.finfo(torch.float32).eps)
    gamma.div_(gamma.sum(dim=-1, keepdim=True))
    libraries = [
        torch.randn(
            _shape(recipe, dimensions),
            dtype=torch.float32,
            generator=generator,
            device="cpu",
        ).mul(float(recipe.get("scale", 0.5)))
        for recipe in recipes[4:]
    ]
    return [
        _to_device(z, device),
        _to_device(z_c, device),
        _to_device(category, device),
        _to_device(gamma, device),
        _to_device(libraries[0], device),
        _to_device(libraries[1], device),
    ]


def generate_specialized(
    kind: str,
    dimensions: Mapping[str, Any],
    recipes_or_settings: Any,
    generator: torch.Generator,
    device: torch.device | str,
) -> list[Any] | None:
    """Generate a source-faithful specialized argument list.

    ``recipes_or_settings`` may be the full ``contract.generator.settings``
    mapping, the argument recipe sequence, or ``(recipes, settings)``.  An
    unsupported ``kind`` returns ``None`` so callers can fall through to the
    generic declarative generator.
    """

    if kind not in _SUPPORTED_KINDS:
        return None
    _require_cpu_generator(generator)
    recipes, settings = _configuration(recipes_or_settings)
    dispatch = {
        "t5_reused_position_bias": lambda: _generate_t5(
            dimensions, recipes, generator, device
        ),
        "dnabert_alibi": lambda: _generate_dnabert(
            dimensions, recipes, generator, device
        ),
        "esm_self_attention": lambda: _generate_esm(
            dimensions, recipes, settings, generator, device
        ),
        "positive_count_matrix": lambda: _generate_positive_counts(
            dimensions, recipes, generator, device
        ),
        "signed_graph_edges": lambda: _generate_signed_graph(
            dimensions, recipes, generator, device
        ),
        "softmax_pool_linked_length": lambda: _generate_softmax_pool(
            dimensions, recipes, generator, device
        ),
        "sequence_to_pair_linked_pool": lambda: _generate_sequence_to_pair(
            dimensions, recipes, generator, device
        ),
        "molebert_edge_attributes": lambda: _generate_molebert(
            dimensions, recipes, generator, device
        ),
        "scmvp_decoder": lambda: _generate_scmvp(
            dimensions, recipes, generator, device
        ),
    }
    return dispatch[kind]()


def _arguments(inputs: Sequence[Any], count: int, kind: str) -> tuple[Any, ...]:
    if isinstance(inputs, (str, bytes)) or not isinstance(inputs, Sequence):
        raise TypeError(f"{kind} inputs must be an ordered sequence")
    values = tuple(inputs)
    if len(values) != count:
        raise ValueError(f"{kind} expects {count} inputs, got {len(values)}")
    return values


def _tensor(
    value: Any,
    *,
    name: str,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    finite: bool = True,
) -> torch.Tensor:
    if type(value) is not torch.Tensor:
        raise TypeError(f"{name} must be a standard torch.Tensor")
    if tuple(value.shape) != shape:
        raise ValueError(f"{name} has shape {tuple(value.shape)}, expected {shape}")
    if value.dtype != dtype:
        raise TypeError(f"{name} has dtype {value.dtype}, expected {dtype}")
    if (
        finite
        and value.dtype.is_floating_point
        and not bool(torch.isfinite(value).all())
    ):
        raise ValueError(f"{name} must contain only finite values")
    return value


def _validate_edge_index(
    edge_index: Any,
    *,
    node_count: int,
    edge_count: int,
    topology: str,
) -> torch.Tensor:
    edge_index = _tensor(
        edge_index,
        name="edge_index",
        shape=(2, edge_count),
        dtype=torch.int64,
    )
    if int(edge_index.min()) < 0 or int(edge_index.max()) >= node_count:
        raise ValueError("edge_index contains an endpoint outside the node range")
    if bool((edge_index[0] == edge_index[1]).any()):
        raise ValueError("edge_index contains a forbidden self edge")
    if topology in {"bidirectional_chain", "offset_cycle"}:
        expected = _edge_index_cpu(
            node_count,
            edge_count,
            topology,
            torch.Generator(device="cpu").manual_seed(0),
        ).to(edge_index.device)
        if not torch.equal(edge_index, expected):
            raise ValueError(f"edge_index does not implement {topology}")
    elif topology != "random":
        raise ValueError(f"Unsupported graph topology {topology!r}")
    return edge_index


def _validate_t5(
    inputs: Sequence[Any], dimensions: Mapping[str, Any], settings: Mapping[str, Any]
) -> None:
    hidden, mask, key_value, bias = _arguments(inputs, 4, "t5_reused_position_bias")
    batch = _integer_dimension(dimensions, "batch_size")
    length = _integer_dimension(dimensions, "query_length")
    width = _integer_dimension(dimensions, "d_model")
    heads = _integer_dimension(dimensions, "num_heads")
    _tensor(
        hidden, name="hidden_states", shape=(batch, length, width), dtype=torch.float32
    )
    if key_value is not None:
        raise ValueError("Reused-bias T5 self-attention requires key_value_states=None")
    bias = _tensor(
        bias,
        name="position_bias",
        shape=(batch, heads, length, length),
        dtype=torch.float32,
    )
    semantics = dimensions.get("mask_semantics")
    if semantics is None:
        semantics = (
            "strict_causal"
            if getattr(mask, "shape", (0, 0, 0, 0))[-2] == length
            else "all_valid"
        )
    if semantics == "strict_causal":
        mask = _tensor(
            mask,
            name="mask",
            shape=(batch, 1, length, length),
            dtype=torch.float32,
        )
        masked_value = -1.0e9
        recipes, _ = _configuration(settings)
        if len(recipes) >= 2:
            masked_value = float(recipes[1].get("masked_value", masked_value))
        expected = _causal_mask_cpu(
            batch,
            length,
            dtype=torch.float32,
            masked_value=masked_value,
        ).to(mask.device)
        if not torch.equal(mask, expected):
            raise ValueError("T5 decoder mask is not the exact strict-causal mask")
        future = torch.triu(
            torch.ones((length, length), dtype=torch.bool, device=bias.device),
            diagonal=1,
        )
        if future.any() and not bool((bias[..., future] < masked_value / 2.0).all()):
            raise ValueError("T5 reused position_bias does not mask every future key")
    elif semantics == "all_valid":
        mask = _tensor(
            mask,
            name="mask",
            shape=(batch, 1, 1, length),
            dtype=torch.float32,
        )
        if bool((mask != 0).any()):
            raise ValueError("T5 encoder all-valid mask must be exactly zero")
    else:
        raise ValueError(f"Unsupported T5 mask semantics {semantics!r}")


def _validate_dnabert(inputs: Sequence[Any], dimensions: Mapping[str, Any]) -> None:
    hidden, mask, alibi = _arguments(inputs, 3, "dnabert_alibi")
    batch = _integer_dimension(dimensions, "batch_size")
    length = _integer_dimension(dimensions, "sequence_length")
    width = _integer_dimension(dimensions, "hidden_size")
    heads = _integer_dimension(dimensions, "num_heads")
    _tensor(
        hidden, name="hidden_states", shape=(batch, length, width), dtype=torch.float32
    )
    mask = _tensor(
        mask,
        name="attention_mask",
        shape=(batch, 1, 1, length),
        dtype=torch.float32,
    )
    expected_mask = _right_padding_additive_mask_cpu(
        batch,
        length,
        density=float(dimensions.get("mask_density", 0.0)),
        dtype=torch.float32,
        masked_value=-10000.0,
    ).to(mask.device)
    if not torch.equal(mask, expected_mask):
        raise ValueError("DNABERT attention_mask violates right-padding semantics")
    alibi = _tensor(
        alibi,
        name="alibi",
        shape=(1, heads, length, length),
        dtype=torch.float32,
    )
    if not torch.equal(alibi, _alibi_cpu(heads, length).to(alibi.device)):
        raise ValueError("DNABERT ALiBi does not match the source head-slope formula")


def _validate_esm(
    inputs: Sequence[Any], dimensions: Mapping[str, Any], settings: Mapping[str, Any]
) -> None:
    key, mask, need_head_weights, need_weights, query, value = _arguments(
        inputs, 6, "esm_self_attention"
    )
    shape = (
        _integer_dimension(dimensions, "sequence_length"),
        _integer_dimension(dimensions, "batch_size"),
        _integer_dimension(dimensions, "embed_dim"),
    )
    key = _tensor(key, name="key", shape=shape, dtype=torch.float32)
    query = _tensor(query, name="query", shape=shape, dtype=torch.float32)
    value = _tensor(value, name="value", shape=shape, dtype=torch.float32)
    if not torch.equal(query, key) or not torch.equal(value, key):
        raise ValueError(
            "ESM self-attention requires value-identical key, query, and value"
        )
    if need_head_weights is not bool(settings.get("need_head_weights", False)):
        raise ValueError("ESM need_head_weights does not match the task contract")
    if need_weights is not bool(settings.get("need_weights", True)):
        raise ValueError("ESM need_weights does not match the task contract")
    mode = dimensions.get("padding_mode", "none")
    if mode == "none":
        if mask is not None:
            raise ValueError("ESM padding_mode=none requires key_padding_mask=None")
        return
    mask = _tensor(
        mask,
        name="key_padding_mask",
        shape=(shape[1], shape[0]),
        dtype=torch.bool,
    )
    expected = _right_padding_bool_mask_cpu(shape[1], shape[0], mode)
    assert expected is not None
    if not torch.equal(mask, expected.to(mask.device)):
        raise ValueError("ESM key_padding_mask violates right-padding polarity")


def _validate_positive_counts(
    inputs: Sequence[Any], dimensions: Mapping[str, Any]
) -> None:
    counts, xrep = _arguments(inputs, 2, "positive_count_matrix")
    counts = _tensor(
        counts,
        name="counts",
        shape=(
            _integer_dimension(dimensions, "batch_size"),
            _integer_dimension(dimensions, "input_features"),
        ),
        dtype=torch.float32,
    )
    if xrep is not None:
        raise ValueError("The selected SCGLUE DataEncoder contract requires xrep=None")
    if bool((counts < 0).any()) or not torch.equal(counts, counts.round()):
        raise ValueError("SCGLUE count input must contain nonnegative integer counts")
    if not bool((counts.sum(dim=1) > 0).all()):
        raise ValueError("Every SCGLUE count row must have a positive total")


def _validate_signed_graph(
    inputs: Sequence[Any], dimensions: Mapping[str, Any]
) -> None:
    features, edge_index, signs = _arguments(inputs, 3, "signed_graph_edges")
    nodes = _integer_dimension(dimensions, "node_count")
    edges = _integer_dimension(dimensions, "edge_count")
    _tensor(
        features,
        name="v",
        shape=(nodes, _integer_dimension(dimensions, "latent_dim")),
        dtype=torch.float32,
    )
    _validate_edge_index(
        edge_index,
        node_count=nodes,
        edge_count=edges,
        topology=str(dimensions.get("graph_topology", "offset_cycle")),
    )
    signs = _tensor(signs, name="edge_sign", shape=(edges,), dtype=torch.float32)
    if not bool(((signs == -1.0) | (signs == 1.0)).all()):
        raise ValueError("edge_sign must contain exact values in {-1,+1}")


def _validate_softmax_pool(
    inputs: Sequence[Any], dimensions: Mapping[str, Any]
) -> None:
    (value,) = _arguments(inputs, 1, "softmax_pool_linked_length")
    batch = _integer_dimension(dimensions, "batch_size")
    channels = _integer_dimension(dimensions, "channels")
    length = _integer_dimension(dimensions, "sequence_length")
    pool = _integer_dimension(dimensions, "pool_size")
    value = _tensor(
        value,
        name="x",
        shape=(batch, channels, length),
        dtype=torch.float32,
    )
    if length % pool:
        raise ValueError("sequence_length must be divisible by pool_size")
    if dimensions.get("pooled_length", length // pool) != length // pool:
        raise ValueError("pooled_length is not linked to sequence_length/pool_size")
    if not value.is_contiguous():
        raise ValueError("SoftmaxPooling1D input must use contiguous NCL layout")


def _validate_sequence_to_pair(
    inputs: Sequence[Any], dimensions: Mapping[str, Any]
) -> None:
    (value,) = _arguments(inputs, 1, "sequence_to_pair_linked_pool")
    batch = _integer_dimension(dimensions, "batch_size")
    length = _integer_dimension(dimensions, "sequence_length")
    width = _integer_dimension(dimensions, "d_model")
    pool = _integer_dimension(dimensions, "pool_size")
    value = _tensor(
        value,
        name="x",
        shape=(batch, length, width),
        dtype=torch.float32,
    )
    if length % pool:
        raise ValueError("sequence_length must be divisible by pool_size")
    if dimensions.get("pooled_length", length // pool) != length // pool:
        raise ValueError("pooled_length is not linked to sequence_length/pool_size")
    expected_stride = (length * width, 1, length)
    if value.stride() != expected_stride:
        raise ValueError(
            f"SequenceToPair input stride is {value.stride()}, expected {expected_stride}"
        )


def _validate_molebert(inputs: Sequence[Any], dimensions: Mapping[str, Any]) -> None:
    features, edge_index, edge_attr = _arguments(inputs, 3, "molebert_edge_attributes")
    nodes = _integer_dimension(dimensions, "node_count")
    edges = _integer_dimension(dimensions, "edge_count")
    _tensor(
        features,
        name="x",
        shape=(nodes, _integer_dimension(dimensions, "input_width")),
        dtype=torch.float32,
    )
    _validate_edge_index(
        edge_index,
        node_count=nodes,
        edge_count=edges,
        topology=str(dimensions.get("graph_topology", "offset_cycle")),
    )
    edge_attr = _tensor(
        edge_attr,
        name="edge_attr",
        shape=(edges, _integer_dimension(dimensions, "edge_attribute_width")),
        dtype=torch.int64,
    )
    if edge_attr.shape[1] != 2:
        raise ValueError("Mole-BERT edge_attr must have exactly two columns")
    if int(edge_attr[:, 0].min()) < 0 or int(
        edge_attr[:, 0].max()
    ) >= _integer_dimension(dimensions, "bond_type_count"):
        raise ValueError("Mole-BERT bond type is outside its embedding vocabulary")
    if int(edge_attr[:, 1].min()) < 0 or int(
        edge_attr[:, 1].max()
    ) >= _integer_dimension(dimensions, "bond_direction_count"):
        raise ValueError("Mole-BERT bond direction is outside its embedding vocabulary")


def _validate_scmvp(inputs: Sequence[Any], dimensions: Mapping[str, Any]) -> None:
    z, z_c, category, gamma, library_atac, library_scale = _arguments(
        inputs, 6, "scmvp_decoder"
    )
    batch = _integer_dimension(dimensions, "batch_size")
    latent = _integer_dimension(dimensions, "latent_dim")
    clusters = _integer_dimension(dimensions, "cluster_count")
    _tensor(z, name="z", shape=(batch, latent), dtype=torch.float32)
    _tensor(z_c, name="z_c", shape=(batch, latent), dtype=torch.float32)
    category = _tensor(
        category,
        name="input_2",
        shape=(batch, _integer_dimension(dimensions, "category_width")),
        dtype=torch.int64,
    )
    if bool((category != 0).any()):
        raise ValueError("scMVP inactive category placeholder must be all zero")
    gamma = _tensor(gamma, name="gamma", shape=(batch, clusters), dtype=torch.float32)
    if not bool((gamma > 0).all()) or not torch.allclose(
        gamma.sum(dim=-1),
        torch.ones(batch, dtype=gamma.dtype, device=gamma.device),
        atol=1.0e-6,
        rtol=1.0e-6,
    ):
        raise ValueError("scMVP gamma must be a strictly positive row simplex")
    for name, value in (
        ("libary_atac", library_atac),
        ("libary_scale", library_scale),
    ):
        value = _tensor(value, name=name, shape=(batch, 1), dtype=torch.float32)
        exponentiated = torch.exp(value)
        if not bool(torch.isfinite(exponentiated).all()) or not bool(
            (exponentiated > 0).all()
        ):
            raise ValueError(f"{name} must exponentiate to finite positive values")


def validate_specialized(
    kind: str,
    inputs: Sequence[Any],
    dimensions: Mapping[str, Any],
    settings: Mapping[str, Any] | Sequence[Mapping[str, Any]],
) -> bool | None:
    """Validate source-defined relationships for a specialized family.

    Returns ``True`` for a recognized and valid family and ``None`` for an
    unsupported family.  Contract violations raise ``TypeError`` or
    ``ValueError`` with a field-specific explanation.
    """

    if kind not in _SUPPORTED_KINDS:
        return None
    _, normalized_settings = _configuration(settings)
    dispatch = {
        "t5_reused_position_bias": lambda: _validate_t5(
            inputs, dimensions, settings if isinstance(settings, Mapping) else {}
        ),
        "dnabert_alibi": lambda: _validate_dnabert(inputs, dimensions),
        "esm_self_attention": lambda: _validate_esm(
            inputs, dimensions, normalized_settings
        ),
        "positive_count_matrix": lambda: _validate_positive_counts(inputs, dimensions),
        "signed_graph_edges": lambda: _validate_signed_graph(inputs, dimensions),
        "softmax_pool_linked_length": lambda: _validate_softmax_pool(
            inputs, dimensions
        ),
        "sequence_to_pair_linked_pool": lambda: _validate_sequence_to_pair(
            inputs, dimensions
        ),
        "molebert_edge_attributes": lambda: _validate_molebert(inputs, dimensions),
        "scmvp_decoder": lambda: _validate_scmvp(inputs, dimensions),
    }
    dispatch[kind]()
    return True


__all__ = ["generate_specialized", "validate_specialized"]
