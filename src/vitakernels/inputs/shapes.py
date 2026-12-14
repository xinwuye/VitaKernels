"""Safe symbolic shape resolution for task input and output contracts."""

from __future__ import annotations

import ast
import re
from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any

import torch

from vitakernels.evaluation.schema import CaseSpec, ControlStatus, InputKind, OutputSpec, TaskContract


class ShapeContractError(RuntimeError):
    pass


_SYMBOL_REFERENCE = re.compile(r"\$([A-Za-z_][A-Za-z0-9_]*)")


def _normalize_shape_expression(expression: str) -> str:
    """Translate the contract DSL's ``$symbol`` references for safe AST parsing."""

    normalized = _SYMBOL_REFERENCE.sub(r"\1", expression)
    if "$" in normalized:
        raise ShapeContractError(f"Invalid shape expression {expression!r}")
    return normalized


def _resolve_path(value: tuple[Any, ...], path: str) -> Any:
    try:
        node = ast.parse(path, mode="eval").body
    except SyntaxError as error:
        raise ShapeContractError(f"Invalid input field path {path!r}") from error

    def resolve(current: ast.expr) -> Any:
        if isinstance(current, ast.Name) and current.id == "args":
            return value
        if isinstance(current, ast.Subscript):
            container = resolve(current.value)
            index_node = current.slice
            if not isinstance(index_node, ast.Constant) or not isinstance(
                index_node.value, (int, str)
            ):
                raise ShapeContractError(
                    f"Unsupported subscript in input field path {path!r}"
                )
            try:
                return container[index_node.value]
            except (IndexError, KeyError, TypeError) as error:
                raise ShapeContractError(
                    f"Input field path does not exist: {path!r}"
                ) from error
        raise ShapeContractError(f"Unsupported input field path expression: {path!r}")

    return resolve(node)


def _evaluate_node(node: ast.expr, dimensions: Mapping[str, int]) -> Fraction:
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, int)
        and not isinstance(node.value, bool)
    ):
        return Fraction(node.value)
    if isinstance(node, ast.Name):
        if node.id not in dimensions:
            raise ShapeContractError(f"Unbound shape symbol {node.id!r}")
        return Fraction(dimensions[node.id])
    if isinstance(node, ast.BinOp):
        left = _evaluate_node(node.left, dimensions)
        right = _evaluate_node(node.right, dimensions)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            if right == 0:
                raise ShapeContractError("Division by zero in shape expression")
            return left / right
    raise ShapeContractError(
        "Shape expressions may contain only integer constants, symbols, and +, -, *, /"
    )


def evaluate_shape_dimension(
    expression: int | str, dimensions: Mapping[str, int]
) -> int:
    if isinstance(expression, int) and not isinstance(expression, bool):
        result = expression
    elif isinstance(expression, str):
        normalized = _normalize_shape_expression(expression)
        try:
            tree = ast.parse(normalized, mode="eval")
        except SyntaxError as error:
            raise ShapeContractError(
                f"Invalid shape expression {expression!r}"
            ) from error
        value = _evaluate_node(tree.body, dimensions)
        if value.denominator != 1:
            raise ShapeContractError(
                f"Shape expression {expression!r} is not integral: {value}"
            )
        result = value.numerator
    else:
        raise ShapeContractError(f"Unsupported shape dimension {expression!r}")
    if result < 0:
        raise ShapeContractError(f"Shape dimension cannot be negative: {result}")
    return result


def _initial_dimensions(contract: TaskContract, case: CaseSpec) -> dict[str, int]:
    dimensions: dict[str, int] = {}
    for control in contract.controls:
        if control.status == ControlStatus.VARIABLE:
            value = case.parameters[control.name]
        elif control.status == ControlStatus.FIXED:
            value = control.fixed_value
        else:
            continue
        if isinstance(value, int) and not isinstance(value, bool):
            dimensions[control.name] = value
    return dimensions


def _bind_or_check_dimension(
    declaration: int | str,
    actual: int,
    dimensions: dict[str, int],
    *,
    path: str,
) -> None:
    if (
        isinstance(declaration, str)
        and declaration.isidentifier()
        and declaration not in dimensions
    ):
        dimensions[declaration] = actual
        return
    expected = evaluate_shape_dimension(declaration, dimensions)
    if actual != expected:
        raise ShapeContractError(
            f"Shape contract failed at {path}: expected {expected}, got {actual}"
        )


def bind_and_validate_input_dimensions(
    inputs: tuple[Any, ...],
    contract: TaskContract,
    case: CaseSpec,
) -> dict[str, int]:
    dimensions = _initial_dimensions(contract, case)
    for field in contract.input_fields:
        try:
            value = _resolve_path(inputs, field.path)
        except ShapeContractError:
            if field.optional:
                continue
            raise

        if field.kind == InputKind.TENSOR:
            if not torch.is_tensor(value):
                raise ShapeContractError(
                    f"Input field {field.path} must be a tensor, got {type(value).__name__}"
                )
            actual_dtype = str(value.dtype).removeprefix("torch.")
            if actual_dtype not in field.dtypes:
                raise ShapeContractError(
                    f"Input dtype contract failed at {field.path}: "
                    f"expected one of {field.dtypes}, got {actual_dtype}"
                )
            if not field.dynamic_shape and value.ndim != len(field.shape):
                raise ShapeContractError(
                    f"Input rank contract failed at {field.path}: "
                    f"expected {len(field.shape)}, got {value.ndim}"
                )
            if not field.dynamic_shape:
                for index, (declaration, actual) in enumerate(
                    zip(field.shape, value.shape, strict=True)
                ):
                    _bind_or_check_dimension(
                        declaration,
                        int(actual),
                        dimensions,
                        path=f"{field.path}.shape[{index}]",
                    )
        elif field.kind == InputKind.MAPPING:
            if not isinstance(value, Mapping):
                raise ShapeContractError(f"Input field {field.path} must be a mapping")
        elif field.kind == InputKind.SEQUENCE:
            if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
                raise ShapeContractError(
                    f"Input field {field.path} must be a non-string sequence"
                )
        elif field.kind == InputKind.SCALAR:
            if torch.is_tensor(value) or isinstance(value, (Mapping, list, tuple)):
                raise ShapeContractError(
                    f"Input field {field.path} must be a scalar value"
                )
    return dimensions


def validate_output_shapes(
    flattened_output: list[tuple[str, Any]],
    output_spec: OutputSpec,
    dimensions: Mapping[str, int],
) -> None:
    bound_dimensions = dict(dimensions)
    contract_by_path = {leaf.path: leaf for leaf in output_spec.leaves}
    actual_paths = [path for path, _ in flattened_output]
    if set(actual_paths) != set(contract_by_path):
        raise ShapeContractError(
            f"Output structure violates contract: actual={actual_paths!r}, "
            f"declared={sorted(contract_by_path)!r}"
        )
    for path, value in flattened_output:
        leaf = contract_by_path[path]
        if leaf.kind == "scalar":
            if torch.is_tensor(value) or isinstance(value, (Mapping, list, tuple)):
                raise ShapeContractError(f"Output leaf {path} must be a scalar")
            observed_type = "none" if value is None else type(value).__name__
            if leaf.dtype != observed_type:
                raise ShapeContractError(
                    f"Output scalar contract failed at {path}: "
                    f"expected {leaf.dtype}, got {observed_type}"
                )
            continue
        if not torch.is_tensor(value):
            raise ShapeContractError(f"Output leaf {path} must be a tensor")
        if leaf.dynamic_shape:
            continue
        if value.ndim != len(leaf.shape):
            raise ShapeContractError(
                f"Output rank contract failed at {path}: "
                f"expected {len(leaf.shape)}, got {value.ndim}"
            )
        for index, (declaration, actual) in enumerate(
            zip(leaf.shape, value.shape, strict=True)
        ):
            try:
                _bind_or_check_dimension(
                    declaration,
                    int(actual),
                    bound_dimensions,
                    path=f"{path}.shape[{index}]",
                )
            except ShapeContractError as error:
                raise ShapeContractError(
                    f"Output shape contract failed: {error}"
                ) from error
        expected = tuple(
            evaluate_shape_dimension(dimension, bound_dimensions)
            for dimension in leaf.shape
        )
        if tuple(value.shape) != expected:
            raise ShapeContractError(
                f"Output shape contract failed at {path}: expected {expected}, got {tuple(value.shape)}"
            )
