"""Explicit support for homogeneous DGL graphs in the safe worker protocol."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Any

import torch


def is_dgl_graph(value: Any) -> bool:
    """Recognize DGL graphs without importing DGL for tensor-only tasks."""
    value_type = type(value)
    return (
        value_type.__name__ == "DGLGraph"
        and value_type.__module__.startswith("dgl.")
        and callable(getattr(value, "edges", None))
        and callable(getattr(value, "num_nodes", None))
        and hasattr(value, "ndata")
        and hasattr(value, "edata")
    )


def require_homogeneous_dgl_graph(value: Any) -> None:
    if not is_dgl_graph(value):
        raise TypeError(f"Expected a DGLGraph, got {type(value).__name__}")
    if not bool(getattr(value, "is_homogeneous", False)):
        raise TypeError("The worker protocol supports only homogeneous DGL graphs")


def decompose_dgl_graph(value: Any) -> dict[str, Any]:
    require_homogeneous_dgl_graph(value)
    source, target = value.edges(order="eid")
    return {
        "num_nodes": int(value.num_nodes()),
        "idtype": str(value.idtype).removeprefix("torch."),
        "source": source,
        "target": target,
        "node_data": {str(key): item for key, item in value.ndata.items()},
        "edge_data": {str(key): item for key, item in value.edata.items()},
        "batch_num_nodes": value.batch_num_nodes(),
        "batch_num_edges": value.batch_num_edges(),
    }


def compose_dgl_graph(payload: Mapping[str, Any]) -> Any:
    expected = {
        "num_nodes",
        "idtype",
        "source",
        "target",
        "node_data",
        "edge_data",
        "batch_num_nodes",
        "batch_num_edges",
    }
    if set(payload) != expected:
        raise ValueError("Malformed homogeneous DGL graph payload")
    try:
        import dgl
    except ImportError as error:
        raise RuntimeError("DGL graph input requires the dgl package") from error

    source = payload["source"]
    target = payload["target"]
    if not torch.is_tensor(source) or not torch.is_tensor(target):
        raise TypeError("DGL source and target indices must be tensors")
    if source.device.type != "cpu" or target.device.type != "cpu":
        raise ValueError("Decoded DGL topology must be CPU-staged")
    if source.ndim != 1 or target.ndim != 1 or source.shape != target.shape:
        raise ValueError("DGL source and target indices must be equal-length vectors")
    idtype_name = payload["idtype"]
    if idtype_name not in {"int32", "int64"}:
        raise ValueError(f"Unsupported DGL index dtype: {idtype_name!r}")
    idtype = getattr(torch, idtype_name)
    if source.dtype != idtype or target.dtype != idtype:
        raise ValueError("DGL topology dtype does not match the declared idtype")
    num_nodes = payload["num_nodes"]
    if not isinstance(num_nodes, int) or isinstance(num_nodes, bool) or num_nodes < 0:
        raise ValueError("DGL num_nodes must be a non-negative integer")
    node_data = payload["node_data"]
    edge_data = payload["edge_data"]
    if not isinstance(node_data, dict) or not isinstance(edge_data, dict):
        raise TypeError("DGL feature stores must be dictionaries")

    graph = dgl.graph(
        (source, target),
        num_nodes=num_nodes,
        idtype=idtype,
        device="cpu",
    )
    for key, tensor in node_data.items():
        if not isinstance(key, str) or not torch.is_tensor(tensor):
            raise TypeError("DGL node features require string keys and tensors")
        graph.ndata[key] = tensor
    for key, tensor in edge_data.items():
        if not isinstance(key, str) or not torch.is_tensor(tensor):
            raise TypeError("DGL edge features require string keys and tensors")
        graph.edata[key] = tensor

    batch_num_nodes = payload["batch_num_nodes"]
    batch_num_edges = payload["batch_num_edges"]
    if not torch.is_tensor(batch_num_nodes) or not torch.is_tensor(batch_num_edges):
        raise TypeError("DGL batch metadata must be tensors")
    graph.set_batch_num_nodes(batch_num_nodes)
    graph.set_batch_num_edges(batch_num_edges)
    return graph


def clone_dgl_graph(value: Any) -> Any:
    payload = decompose_dgl_graph(value)

    def clone_to_cpu(item: Any) -> Any:
        if torch.is_tensor(item):
            return item.detach().to(device="cpu").clone()
        if isinstance(item, dict):
            return {key: clone_to_cpu(tensor) for key, tensor in item.items()}
        return item

    cloned = {
        key: clone_to_cpu(item)
        for key, item in payload.items()
    }
    device = value.device
    return compose_dgl_graph(cloned).to(device)


def move_dgl_graph(value: Any, device: torch.device) -> Any:
    require_homogeneous_dgl_graph(value)
    return value.to(device)


def iter_dgl_graph_tensors(value: Any, path: str) -> Iterator[tuple[str, torch.Tensor]]:
    require_homogeneous_dgl_graph(value)
    source, target = value.edges(order="eid")
    yield f"{path}.edges.source", source
    yield f"{path}.edges.target", target
    for key, tensor in value.ndata.items():
        yield f"{path}.ndata[{key!r}]", tensor
    for key, tensor in value.edata.items():
        yield f"{path}.edata[{key!r}]", tensor
