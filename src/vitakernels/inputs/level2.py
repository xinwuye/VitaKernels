"""Declarative, deterministic generators for single-file Level-2 tasks."""

from __future__ import annotations

import ast
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from vitakernels.inputs.generation import cpu_generator
from vitakernels.evaluation.schema import (
    CasePurpose,
    CaseSpec,
    ControlCategory,
    ControlStatus,
    EvaluationSetName,
    PlannedCaseData,
    TaskContract,
)
from vitakernels.inputs.shapes import bind_and_validate_input_dimensions, evaluate_shape_dimension
from vitakernels.inputs.level2_specialized_001_027 import (
    generate_specialized as generate_specialized_001_027,
)
from vitakernels.inputs.level2_specialized_001_027 import (
    validate_specialized as validate_specialized_001_027,
)
from vitakernels.inputs.level2_specialized_028_053 import (
    generate_specialized as generate_specialized_028_053,
)
from vitakernels.inputs.level2_specialized_028_053 import (
    validate_specialized as validate_specialized_028_053,
)


_DTYPES = {
    name: getattr(torch, name)
    for name in (
        "bool",
        "uint8",
        "int8",
        "int16",
        "int32",
        "int64",
        "float16",
        "bfloat16",
        "float32",
        "float64",
    )
}

_STRUCTURAL_CONTROL_CATEGORIES = {
    ControlCategory.SHAPE,
    ControlCategory.BATCH,
    ControlCategory.GRAPH_SIZE,
}


def _control_values(contract: TaskContract, case: CaseSpec) -> dict[str, Any]:
    values: dict[str, Any] = {}
    for control in contract.controls:
        if control.status.value == "variable":
            values[control.name] = case.parameters[control.name]
        elif control.status.value == "fixed":
            values[control.name] = control.fixed_value
    return values


def _resolve(value: Any, dimensions: Mapping[str, Any]) -> Any:
    if isinstance(value, dict) and set(value) == {"control"}:
        return dimensions[value["control"]]
    if isinstance(value, str) and value.startswith("$"):
        return dimensions[value[1:]]
    return value


def _shape(parts: Sequence[Any], dimensions: Mapping[str, Any]) -> tuple[int, ...]:
    numeric = {
        key: int(value)
        for key, value in dimensions.items()
        if isinstance(value, int) and not isinstance(value, bool)
    }
    return tuple(
        evaluate_shape_dimension(part, numeric)
        if isinstance(part, (int, str))
        else int(_resolve(part, dimensions))
        for part in parts
    )


def _integer(value: Any, dimensions: Mapping[str, Any]) -> int:
    resolved = _resolve(value, dimensions)
    if isinstance(resolved, int) and not isinstance(resolved, bool):
        return resolved
    if isinstance(resolved, str):
        numeric = {
            key: int(item)
            for key, item in dimensions.items()
            if isinstance(item, int) and not isinstance(item, bool)
        }
        return evaluate_shape_dimension(resolved, numeric)
    raise TypeError(f"Expected an integer or integer expression, got {resolved!r}")


def _activation(
    shape: tuple[int, ...],
    *,
    dtype: torch.dtype,
    generator: torch.Generator,
    device: torch.device,
    family: str,
    scale: float,
    mean: float,
) -> torch.Tensor:
    sampling_dtype = (
        torch.float32 if dtype in {torch.float16, torch.bfloat16} else dtype
    )
    if family == "normal":
        value = torch.randn(
            shape, generator=generator, dtype=sampling_dtype, device="cpu"
        )
    elif family == "uniform":
        value = torch.rand(
            shape, generator=generator, dtype=sampling_dtype, device="cpu"
        )
        value = value.mul(2.0).sub(1.0).mul(math.sqrt(3.0))
    elif family == "laplace":
        uniform = torch.rand(
            shape, generator=generator, dtype=sampling_dtype, device="cpu"
        )
        centered = uniform.sub(0.5).clamp(-0.499999, 0.499999)
        value = -torch.sign(centered) * torch.log1p(-2.0 * torch.abs(centered))
        value = value / math.sqrt(2.0)
    elif family == "positive":
        value = torch.rand(
            shape, generator=generator, dtype=sampling_dtype, device="cpu"
        )
    else:
        raise ValueError(f"Unsupported activation distribution: {family!r}")
    return value.mul(scale).add(mean).to(device=device, dtype=dtype)


def _apply_layout(
    value: torch.Tensor,
    recipe: Mapping[str, Any],
    dimensions: Mapping[str, Any],
) -> torch.Tensor:
    stride_spec = recipe.get("stride")
    if stride_spec is None:
        return value.contiguous()
    stride = _shape(stride_spec, dimensions)
    target = torch.empty_strided(
        value.shape,
        stride,
        dtype=value.dtype,
        device=value.device,
    )
    target.copy_(value)
    return target


def _edge_index(
    recipe: Mapping[str, Any],
    dimensions: Mapping[str, Any],
    *,
    generator: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    nodes = _integer(recipe["node_count"], dimensions)
    edges = _integer(recipe["edge_count"], dimensions)
    topology = str(_resolve(recipe.get("topology", "offset_cycle"), dimensions))
    if nodes <= 0 or edges <= 0:
        raise ValueError("Graph node and edge counts must be positive")
    if topology == "offset_cycle":
        source = torch.arange(edges, dtype=torch.int64) % nodes
        hop = torch.arange(edges, dtype=torch.int64) // nodes + 1
        target = (source + hop) % nodes
    elif topology == "random":
        source = torch.randint(0, nodes, (edges,), generator=generator)
        target = torch.randint(0, nodes, (edges,), generator=generator)
        if not bool(recipe.get("allow_self", False)) and nodes > 1:
            target = torch.where(target == source, (target + 1) % nodes, target)
    elif topology == "bidirectional_chain":
        base_source = torch.arange(nodes - 1, dtype=torch.int64)
        base_target = base_source + 1
        base = torch.cat(
            [
                torch.stack((base_source, base_target)),
                torch.stack((base_target, base_source)),
            ],
            dim=1,
        )
        repeats = math.ceil(edges / base.shape[1])
        return base.repeat(1, repeats)[:, :edges].to(device=device)
    else:
        raise ValueError(f"Unsupported graph topology: {topology!r}")
    return torch.stack((source, target)).to(device=device)


def _tensor_from_recipe(
    recipe: Mapping[str, Any],
    dimensions: Mapping[str, Any],
    *,
    generator: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    dtype_name = str(recipe.get("dtype", "float32"))
    try:
        dtype = _DTYPES[dtype_name]
    except KeyError as error:
        raise ValueError(f"Unsupported recipe dtype: {dtype_name!r}") from error
    shape = _shape(recipe["shape"], dimensions)
    distribution = str(_resolve(recipe.get("distribution", "normal"), dimensions))
    if distribution == "activation":
        family = str(dimensions.get(recipe.get("family_control", "input_distribution"), "normal"))
        scale = float(dimensions.get(recipe.get("scale_control", "input_scale"), recipe.get("scale", 1.0)))
        value = _activation(
            shape,
            dtype=dtype,
            generator=generator,
            device=device,
            family=family,
            scale=scale,
            mean=float(recipe.get("mean", 0.0)),
        )
    elif distribution in {"normal", "uniform", "laplace", "positive"}:
        value = _activation(
            shape,
            dtype=dtype,
            generator=generator,
            device=device,
            family=distribution,
            scale=float(_resolve(recipe.get("scale", 1.0), dimensions)),
            mean=float(_resolve(recipe.get("mean", 0.0), dimensions)),
        )
    elif distribution == "zeros":
        value = torch.zeros(shape, dtype=dtype, device=device)
    elif distribution == "ones":
        value = torch.ones(shape, dtype=dtype, device=device)
    elif distribution == "randint":
        low = int(_resolve(recipe.get("low", 0), dimensions))
        high = int(_resolve(recipe["high"], dimensions))
        value = torch.randint(
            low,
            high,
            shape,
            generator=generator,
            dtype=dtype,
            device="cpu",
        ).to(device=device)
    elif distribution == "bernoulli":
        probability = float(_resolve(recipe.get("probability", 0.5), dimensions))
        value = torch.rand(shape, generator=generator, device="cpu").lt(probability)
        value = value.to(device=device, dtype=dtype)
    elif distribution == "zero_inflated_activation":
        family = str(
            dimensions.get(recipe.get("family_control", "input_distribution"), "normal")
        )
        scale = float(
            dimensions.get(
                recipe.get("scale_control", "input_scale"), recipe.get("scale", 1.0)
            )
        )
        value = _activation(
            shape,
            dtype=dtype,
            generator=generator,
            device=device,
            family=family,
            scale=scale,
            mean=float(recipe.get("mean", 0.0)),
        )
        probability = float(
            dimensions.get(
                recipe.get("zero_probability_control", "zero_probability"),
                recipe.get("zero_probability", 0.25),
            )
        )
        keep = torch.rand(shape, generator=generator, device="cpu").ge(probability)
        value = value * keep.to(device=device, dtype=dtype)
    elif distribution == "poisson":
        rate = float(_resolve(recipe.get("rate", 2.0), dimensions))
        base = torch.full(shape, rate, dtype=torch.float32)
        value = torch.poisson(base, generator=generator).to(device=device, dtype=dtype)
    elif distribution == "arange":
        if len(shape) == 1:
            value = torch.arange(shape[0], dtype=dtype, device=device)
        elif len(shape) == 2:
            value = torch.arange(shape[-1], dtype=dtype, device=device).expand(shape).clone()
        else:
            raise ValueError("arange recipes support rank one or two")
    elif distribution == "causal_additive_mask":
        length = shape[-1]
        positions = torch.arange(length, device=device)
        allowed = positions[None, :] <= positions[:, None]
        base = torch.zeros((length, length), dtype=dtype, device=device)
        base.masked_fill_(~allowed, float(recipe.get("masked_value", -1.0e9)))
        value = base.reshape((1,) * (len(shape) - 2) + (length, length)).expand(shape).clone()
    elif distribution == "right_padding_additive_mask":
        length = shape[-1]
        density = float(dimensions.get(recipe.get("density_control", "mask_density"), 0.0))
        valid = max(1, length - int(round(length * density)))
        value = torch.zeros(shape, dtype=dtype, device=device)
        value[..., valid:] = float(recipe.get("masked_value", -1.0e9))
    elif distribution == "right_padding_bool_mask":
        length = shape[-1]
        density = float(dimensions.get(recipe.get("density_control", "mask_density"), 0.0))
        valid = max(1, length - int(round(length * density)))
        value = torch.zeros(shape, dtype=torch.bool, device=device)
        value[..., :valid] = True
        value = value.to(dtype=dtype)
    elif distribution == "identity_rotation":
        if shape[-2:] != (3, 3):
            raise ValueError("identity_rotation requires trailing [3, 3]")
        value = torch.eye(3, dtype=dtype, device=device).expand(shape).clone()
    elif distribution == "one_hot_cycle":
        categories = shape[-1]
        indices = torch.arange(math.prod(shape[:-1]), device=device) % categories
        value = torch.nn.functional.one_hot(indices, categories).reshape(shape).to(dtype=dtype)
    elif distribution == "one_hot_random":
        categories = shape[-1]
        indices = torch.randint(
            0,
            categories,
            shape[:-1],
            generator=generator,
            dtype=torch.int64,
            device="cpu",
        )
        value = torch.nn.functional.one_hot(indices, categories).to(device=device, dtype=dtype)
    elif distribution == "simplex":
        if not dtype.is_floating_point:
            raise ValueError("simplex requires a floating-point dtype")
        value = torch.rand(shape, generator=generator, dtype=dtype, device="cpu")
        value = value.add(float(recipe.get("epsilon", 1.0e-3)))
        value = value / value.sum(dim=-1, keepdim=True)
        value = value.to(device=device)
    elif distribution == "categorical_columns":
        highs = tuple(int(item) for item in recipe["highs"])
        if not shape or shape[-1] != len(highs):
            raise ValueError("categorical_columns highs must match the final axis")
        columns = [
            torch.randint(
                int(recipe.get("low", 0)),
                high,
                shape[:-1],
                generator=generator,
                dtype=dtype,
                device="cpu",
            )
            for high in highs
        ]
        value = torch.stack(columns, dim=-1).to(device=device)
    elif distribution == "allowed_values":
        choices = torch.as_tensor(recipe["values"], dtype=dtype, device="cpu")
        indices = torch.randint(
            0,
            choices.numel(),
            shape,
            generator=generator,
            dtype=torch.int64,
            device="cpu",
        )
        value = choices[indices].to(device=device)
    elif distribution == "random_rotation":
        if shape[-2:] != (3, 3):
            raise ValueError("random_rotation requires trailing [3, 3]")
        batch_shape = shape[:-2]
        matrices = torch.randn(
            (*batch_shape, 3, 3), generator=generator, dtype=dtype, device="cpu"
        )
        q, _ = torch.linalg.qr(matrices)
        determinant = torch.linalg.det(q)
        q[..., :, -1] *= torch.where(determinant < 0, -1, 1)[..., None]
        value = q.to(device=device)
    elif distribution == "unit_vectors":
        if not shape or shape[-1] != 3:
            raise ValueError("unit_vectors requires a final dimension of three")
        value = torch.randn(shape, generator=generator, dtype=dtype, device="cpu")
        value = torch.nn.functional.normalize(value, dim=-1).to(device=device)
    elif distribution == "unique_indices":
        population = _integer(recipe["population"], dimensions)
        count = math.prod(shape)
        if count > population:
            raise ValueError("unique_indices requests more values than the population")
        value = torch.randperm(population, generator=generator, dtype=dtype)[:count]
        value = value.reshape(shape).to(device=device)
    elif distribution == "permutation":
        if len(shape) == 1:
            value = torch.randperm(shape[0], generator=generator, dtype=dtype)
        elif len(shape) == 2:
            rows = [
                torch.randperm(shape[1], generator=generator, dtype=dtype)
                for _ in range(shape[0])
            ]
            value = torch.stack(rows)
        else:
            raise ValueError("permutation supports rank-one or rank-two tensors")
        value = value.to(device=device)
    else:
        raise ValueError(f"Unsupported tensor distribution: {distribution!r}")
    return _apply_layout(value, recipe, dimensions)


def _build_value(
    recipe: Any,
    dimensions: Mapping[str, Any],
    *,
    generator: torch.Generator,
    device: torch.device,
    built_arguments: Sequence[Any] = (),
) -> Any:
    if not isinstance(recipe, dict) or "kind" not in recipe:
        return _resolve(recipe, dimensions)
    kind = recipe["kind"]
    if kind == "tensor":
        return _tensor_from_recipe(recipe, dimensions, generator=generator, device=device)
    if kind == "edge_index":
        return _edge_index(recipe, dimensions, generator=generator, device=device)
    if kind == "none":
        return None
    if kind == "scalar":
        return _resolve(recipe["value"], dimensions)
    if kind == "torch_dtype":
        return _DTYPES[str(recipe["value"])]
    if kind == "argument_ref":
        index = int(recipe["index"])
        try:
            value = built_arguments[index]
        except IndexError as error:
            raise ValueError(
                f"argument_ref {index} must refer to an earlier argument"
            ) from error
        return value.clone() if torch.is_tensor(value) else value
    if kind in {"list", "tuple"}:
        items = [
            _build_value(
                item,
                dimensions,
                generator=generator,
                device=device,
                built_arguments=built_arguments,
            )
            for item in recipe.get("items", [])
        ]
        return items if kind == "list" else tuple(items)
    if kind == "dict":
        return {
            key: _build_value(
                item,
                dimensions,
                generator=generator,
                device=device,
                built_arguments=built_arguments,
            )
            for key, item in recipe.get("items", {}).items()
        }
    raise ValueError(f"Unsupported Level-2 recipe kind: {kind!r}")


def plan_case(
    *,
    index: int,
    evaluation_set: EvaluationSetName,
    purpose: CasePurpose,
    planner_seed: int,
    contract: TaskContract,
) -> dict[str, Any]:
    del evaluation_set, planner_seed
    settings = contract.generator.settings
    performance_roles = tuple(settings["performance_roles"])
    role_values = settings["control_role_values"]
    role_locked_controls = frozenset(settings.get("size_role_lock", ()))
    if not performance_roles:
        raise ValueError("Level-2 contracts require non-empty performance_roles")

    parameters: dict[str, Any] = {}
    coverage: list[str] = []
    role: str | None = None
    if purpose == CasePurpose.PERFORMANCE:
        if index >= len(performance_roles):
            raise IndexError(
                f"Performance case index {index} exceeds the declared roles"
            )
        role = str(performance_roles[index])

    for control in contract.controls:
        if control.status != ControlStatus.VARIABLE:
            continue
        try:
            raw_values = tuple(role_values[control.name])
        except KeyError as error:
            raise KeyError(
                f"Variable control {control.name!r} lacks control_role_values"
            ) from error
        if len(raw_values) != len(performance_roles):
            raise ValueError(
                f"Control {control.name!r} has {len(raw_values)} role values but "
                f"the contract declares {len(performance_roles)} performance roles"
            )

        unique_values: list[Any] = []
        for value in raw_values:
            if value not in unique_values:
                unique_values.append(value)
        domain_choices = list(control.domain.choices or ())
        if domain_choices != unique_values:
            raise ValueError(
                f"Control {control.name!r} role values must cover its categorical "
                f"domain in order; domain={domain_choices!r}, roles={unique_values!r}"
            )

        if purpose == CasePurpose.PERFORMANCE:
            value = raw_values[index]
            coverage.append(f"{control.name}:{role}")
        elif (
            control.category in _STRUCTURAL_CONTROL_CATEGORIES
            or control.name in role_locked_controls
        ):
            # Structural controls share one role so linked axes remain valid.
            value = raw_values[index % len(raw_values)]
            choice_index = domain_choices.index(value)
            coverage.append(f"{control.name}:choice_{choice_index}")
        else:
            # Non-structural controls rotate independently across legal choices.
            offset = sum(
                (position + 1) * byte
                for position, byte in enumerate(control.name.encode("utf-8"))
            )
            choice_index = (index + offset) % len(domain_choices)
            value = domain_choices[choice_index]
            coverage.append(f"{control.name}:choice_{choice_index}")
        parameters[control.name] = value

    return PlannedCaseData(
        parameters=parameters,
        coverage=tuple(coverage),
        role=role,
    ).model_dump(mode="python")


def generate_case(
    *,
    case: CaseSpec,
    contract: TaskContract,
    device: torch.device,
    task_module_path: str | Path,
) -> list[Any]:
    generator = cpu_generator(case.input_seed)
    kind = str(contract.generator.settings.get("generator_kind", "declarative"))
    dimensions = _control_values(contract, case)
    specialized = generate_specialized_001_027(
        kind,
        dimensions,
        contract.generator.settings,
        generator,
        device,
    )
    if specialized is not None:
        return specialized
    specialized = generate_specialized_028_053(
        kind,
        task_module_path,
        dimensions,
        contract.generator.settings,
        generator,
        device,
    )
    if specialized is not None:
        return specialized
    if kind != "declarative":
        raise ValueError(f"Unsupported Level-2 generator_kind: {kind!r}")
    recipes = contract.generator.settings["arguments"]
    arguments: list[Any] = []
    for recipe in recipes:
        arguments.append(
            _build_value(
                recipe,
                dimensions,
                generator=generator,
                device=device,
                built_arguments=arguments,
            )
        )
    return arguments


def _iter_tensors(value: Any):
    if torch.is_tensor(value):
        yield value
    elif (
        type(value).__name__ == "DGLGraph"
        and type(value).__module__.startswith("dgl.")
    ):
        source, target = value.edges(order="eid")
        yield source
        yield target
        for item in value.ndata.values():
            yield from _iter_tensors(item)
        for item in value.edata.values():
            yield from _iter_tensors(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from _iter_tensors(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _iter_tensors(item)


def _input_path(inputs: tuple[Any, ...], path: str) -> Any:
    try:
        node = ast.parse(path, mode="eval").body
    except SyntaxError as error:
        raise ValueError(f"Invalid validation path {path!r}") from error

    def resolve(current: ast.expr) -> Any:
        if isinstance(current, ast.Name) and current.id == "args":
            return inputs
        if isinstance(current, ast.Subscript) and isinstance(
            current.slice, ast.Constant
        ):
            container = resolve(current.value)
            return container[current.slice.value]
        raise ValueError(f"Unsupported validation path {path!r}")

    return resolve(node)


def _validate_rule(
    rule: Mapping[str, Any],
    *,
    inputs: tuple[Any, ...],
    dimensions: Mapping[str, Any],
) -> None:
    kind = str(rule["kind"])
    value = _input_path(inputs, str(rule["path"]))
    if kind == "equal":
        other = _input_path(inputs, str(rule["other"]))
        if not torch.is_tensor(value) or not torch.is_tensor(other) or not torch.equal(
            value, other
        ):
            raise ValueError(f"Validation rule {rule!r} requires equal tensors")
        return
    if kind in {"integer_range", "index_range"}:
        if not torch.is_tensor(value) or value.dtype not in {
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
            torch.uint8,
        }:
            raise TypeError(f"Validation rule {rule!r} requires an integer tensor")
        minimum = _integer(rule.get("minimum", 0), dimensions)
        maximum_exclusive = _integer(rule["maximum_exclusive"], dimensions)
        if value.numel() == 0 or int(value.min()) < minimum or int(value.max()) >= maximum_exclusive:
            raise ValueError(
                f"Tensor at {rule['path']} must lie in "
                f"[{minimum}, {maximum_exclusive})"
            )
        return
    if kind == "edge_index":
        if not torch.is_tensor(value) or value.dtype != torch.int64 or value.ndim != 2 or value.shape[0] != 2:
            raise TypeError(f"Tensor at {rule['path']} must be int64 [2, E]")
        node_count = _integer(rule["node_count"], dimensions)
        if value.numel() == 0 or int(value.min()) < 0 or int(value.max()) >= node_count:
            raise ValueError(f"Edge indices at {rule['path']} must lie in [0, {node_count})")
        if not bool(rule.get("allow_self", True)) and bool((value[0] == value[1]).any()):
            raise ValueError(f"Self edges are forbidden at {rule['path']}")
        return
    if kind in {"nonnegative", "positive"}:
        if not torch.is_tensor(value):
            raise TypeError(f"Validation rule {rule!r} requires a tensor")
        valid = value >= 0 if kind == "nonnegative" else value > 0
        if not bool(valid.all()):
            raise ValueError(f"Tensor at {rule['path']} must be {kind}")
        return
    if kind == "allowed_values":
        if not torch.is_tensor(value):
            raise TypeError(f"Validation rule {rule!r} requires a tensor")
        allowed = torch.as_tensor(rule["values"], dtype=value.dtype, device=value.device)
        if not bool((value[..., None] == allowed).any(dim=-1).all()):
            raise ValueError(f"Tensor at {rule['path']} contains a forbidden value")
        return
    if kind == "categorical_columns":
        if not torch.is_tensor(value):
            raise TypeError(f"Validation rule {rule!r} requires a tensor")
        highs = tuple(int(item) for item in rule["highs"])
        if value.shape[-1] != len(highs):
            raise ValueError("categorical_columns width mismatch")
        for index, high in enumerate(highs):
            column = value[..., index]
            if int(column.min()) < 0 or int(column.max()) >= high:
                raise ValueError(
                    f"Column {index} at {rule['path']} must lie in [0, {high})"
                )
        return
    if kind in {"simplex", "one_hot"}:
        if not torch.is_tensor(value):
            raise TypeError(f"Validation rule {rule!r} requires a tensor")
        tolerance = float(rule.get("tolerance", 1.0e-5))
        if bool((value < -tolerance).any()) or not torch.allclose(
            value.sum(dim=-1),
            torch.ones_like(value.sum(dim=-1)),
            atol=tolerance,
            rtol=0.0,
        ):
            raise ValueError(f"Tensor at {rule['path']} must be a simplex")
        if kind == "one_hot" and not bool(((value == 0) | (value == 1)).all()):
            raise ValueError(f"Tensor at {rule['path']} must be one-hot")
        return
    if kind == "orthonormal_rotation":
        if not torch.is_tensor(value) or value.shape[-2:] != (3, 3):
            raise TypeError(f"Tensor at {rule['path']} must contain 3x3 matrices")
        tolerance = float(rule.get("tolerance", 1.0e-5))
        identity = torch.eye(3, dtype=value.dtype, device=value.device)
        if not torch.allclose(
            value.transpose(-1, -2) @ value,
            identity.expand(value.shape),
            atol=tolerance,
            rtol=tolerance,
        ) or not torch.allclose(
            torch.linalg.det(value),
            torch.ones(value.shape[:-2], dtype=value.dtype, device=value.device),
            atol=tolerance,
            rtol=tolerance,
        ):
            raise ValueError(f"Tensor at {rule['path']} must contain SO(3) rotations")
        return
    if kind == "unit_vectors":
        if not torch.is_tensor(value) or value.shape[-1] != 3:
            raise TypeError(f"Tensor at {rule['path']} must contain 3-vectors")
        tolerance = float(rule.get("tolerance", 1.0e-5))
        if not torch.allclose(
            torch.linalg.vector_norm(value, dim=-1),
            torch.ones(value.shape[:-1], dtype=value.dtype, device=value.device),
            atol=tolerance,
            rtol=tolerance,
        ):
            raise ValueError(f"Tensor at {rule['path']} must contain unit vectors")
        return
    if kind == "stride":
        if not torch.is_tensor(value):
            raise TypeError(f"Validation rule {rule!r} requires a tensor")
        expected = _shape(rule["value"], dimensions)
        if value.stride() != expected:
            raise ValueError(
                f"Tensor at {rule['path']} has stride {value.stride()}, expected {expected}"
            )
        return
    if kind == "mask_has_valid":
        if not torch.is_tensor(value) or value.dtype != torch.bool:
            raise TypeError(f"Tensor at {rule['path']} must be a boolean mask")
        valid = ~value if bool(rule.get("true_is_masked", False)) else value
        if not bool(valid.reshape(valid.shape[0], -1).any(dim=-1).all()):
            raise ValueError(f"Every batch item at {rule['path']} needs a valid entry")
        return
    raise ValueError(f"Unsupported Level-2 validation rule: {kind!r}")


def validate_case(
    *,
    inputs: tuple[Any, ...],
    case: CaseSpec,
    contract: TaskContract,
) -> None:
    dimensions = _control_values(contract, case)
    bound_dimensions = bind_and_validate_input_dimensions(inputs, contract, case)
    for name, value in bound_dimensions.items():
        if name in dimensions and dimensions[name] != value:
            raise ValueError(
                f"Input shape binding for {name!r} disagrees with the case parameter: "
                f"{value!r} != {dimensions[name]!r}"
            )
        dimensions[name] = value
    kind = str(contract.generator.settings.get("generator_kind", "declarative"))
    validate_specialized_001_027(
        kind,
        inputs,
        dimensions,
        contract.generator.settings,
    )
    validate_specialized_028_053(
        kind,
        inputs,
        dimensions,
        contract.generator.settings,
    )
    tensors = list(_iter_tensors(inputs))
    if not tensors:
        raise ValueError("A Level-2 case must contain at least one tensor")
    for tensor in tensors:
        if tensor.numel() == 0:
            raise ValueError("Empty tensors are outside the Level-2 contracts")
        if (tensor.is_floating_point() or tensor.is_complex()) and not bool(
            torch.isfinite(tensor).all()
        ):
            raise ValueError("Generated Level-2 inputs must be finite")
    for rule in contract.generator.settings.get("validation_rules", []):
        _validate_rule(rule, inputs=inputs, dimensions=dimensions)
