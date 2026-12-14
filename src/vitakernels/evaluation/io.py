"""Fail-fast YAML loading and canonical hashing for test-data artifacts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, TypeVar

import yaml
from pydantic import BaseModel

from vitakernels.evaluation.schema import CasePack, CasePackManifest, EvaluationProtocol, TaskContract


ModelT = TypeVar("ModelT", bound=BaseModel)


class _UniqueKeyLoader(yaml.SafeLoader):
    pass


def _construct_mapping(
    loader: _UniqueKeyLoader, node: yaml.MappingNode, deep: bool = False
) -> dict:
    mapping: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in mapping:
            raise ValueError(f"Duplicate YAML key: {key!r}")
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_mapping,
)


def _load_yaml(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(f"Required YAML file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        value = yaml.load(handle, Loader=_UniqueKeyLoader)
    if value is None:
        raise ValueError(f"YAML file is empty: {path}")
    return value


def _load_model(path: Path, model_type: type[ModelT]) -> ModelT:
    return model_type.model_validate(_load_yaml(path))


def load_protocol(path: str | Path) -> EvaluationProtocol:
    return _load_model(Path(path), EvaluationProtocol)


def load_task_contract(
    path: str | Path, *, require_release_ready: bool = True
) -> TaskContract:
    contract = _load_model(Path(path), TaskContract)
    if require_release_ready:
        contract.assert_release_ready()
    return contract


def load_case_pack(path: str | Path) -> CasePack:
    return _load_model(Path(path), CasePack)


def load_case_pack_manifest(path: str | Path) -> CasePackManifest:
    return _load_model(Path(path), CasePackManifest)


def canonical_digest(value: BaseModel | Any) -> str:
    is_contract = isinstance(value, TaskContract)
    if isinstance(value, BaseModel):
        value = value.model_dump(mode="json")
        if is_contract:
            for control in value["controls"]:
                if control.get("final_required_coverage") == []:
                    control.pop("final_required_coverage")
            for field in value.get("input_fields", []):
                if field.get("dynamic_shape") is False:
                    field.pop("dynamic_shape")
            for leaf in value.get("output", {}).get("leaves", []):
                if leaf.get("dtypes") == []:
                    leaf.pop("dtypes")
                if leaf.get("dynamic_shape") is False:
                    leaf.pop("dynamic_shape")
    encoded = json.dumps(
        value,
        ensure_ascii=True,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def file_digest(path: str | Path) -> str:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Required artifact not found: {source}")
    digest = hashlib.sha256()
    with source.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_case_pack(pack: CasePack, path: str | Path) -> None:
    destination = Path(path)
    if destination.exists():
        raise FileExistsError(
            f"Refusing to overwrite an existing case pack: {destination}"
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = pack.model_dump(mode="json")
    with destination.open("x", encoding="utf-8") as handle:
        yaml.safe_dump(payload, handle, sort_keys=False, allow_unicode=False)
