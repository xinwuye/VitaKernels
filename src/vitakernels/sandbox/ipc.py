"""Non-executable bidirectional messages for candidate evaluation."""

from __future__ import annotations

import base64
import io
import json
import math
from collections.abc import Callable
from typing import Any

import torch

from vitakernels.evaluation.graph_transport import compose_dgl_graph, decompose_dgl_graph, is_dgl_graph

_MESSAGE_VERSION = 4
_MAX_HEADER_BYTES = 8 * 1024 * 1024
_MAX_TENSOR_BYTES = 64 * 1024 * 1024 * 1024
_MAX_STRIDED_STORAGE_OVERHEAD_BYTES = 1024 * 1024
_MAX_STRIDED_STORAGE_OVERHEAD_RATIO = 8
_DTYPES = {
    str(dtype).removeprefix("torch."): dtype
    for dtype in (
        torch.bool,
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
        torch.complex64,
        torch.complex128,
    )
}


class WorkerProtocolError(RuntimeError):
    """Raised when an untrusted worker violates the IPC protocol."""


def _reject_nonstandard_json_constant(value: str) -> None:
    raise WorkerProtocolError(f"Worker response contains non-standard JSON: {value}")


def _encode_key(value: Any) -> dict[str, Any]:
    if value is None:
        return {"kind": "none"}
    if isinstance(value, bool):
        return {"kind": "bool", "value": value}
    if isinstance(value, int):
        return {"kind": "int", "value": str(value)}
    if isinstance(value, float):
        return {"kind": "float", "value": value.hex()}
    if isinstance(value, str):
        return {"kind": "str", "value": value}
    if isinstance(value, bytes):
        return {
            "kind": "bytes",
            "value": base64.b64encode(value).decode("ascii"),
        }
    raise TypeError(f"Unsupported dictionary key type: {type(value).__name__}")


def _decode_key(node: Any) -> Any:
    if not isinstance(node, dict) or not isinstance(node.get("kind"), str):
        raise WorkerProtocolError("Malformed dictionary-key node")
    kind = node["kind"]
    if kind == "none" and set(node) == {"kind"}:
        return None
    if kind == "bool" and set(node) == {"kind", "value"}:
        if not isinstance(node["value"], bool):
            raise WorkerProtocolError("Malformed boolean dictionary key")
        return node["value"]
    if kind == "int" and set(node) == {"kind", "value"}:
        try:
            return int(node["value"])
        except (TypeError, ValueError) as error:
            raise WorkerProtocolError("Malformed integer dictionary key") from error
    if kind == "float" and set(node) == {"kind", "value"}:
        try:
            return float.fromhex(node["value"])
        except (TypeError, ValueError) as error:
            raise WorkerProtocolError("Malformed float dictionary key") from error
    if kind == "str" and set(node) == {"kind", "value"}:
        if not isinstance(node["value"], str):
            raise WorkerProtocolError("Malformed string dictionary key")
        return node["value"]
    if kind == "bytes" and set(node) == {"kind", "value"}:
        try:
            return base64.b64decode(node["value"], validate=True)
        except (TypeError, ValueError) as error:
            raise WorkerProtocolError("Malformed bytes dictionary key") from error
    raise WorkerProtocolError(f"Unsupported dictionary-key node kind: {kind!r}")


def _tensor_node(value: torch.Tensor, frame_index: int) -> dict[str, Any]:
    if value.layout != torch.strided:
        raise TypeError(f"Unsupported IPC tensor layout: {value.layout}")
    dtype_name = str(value.dtype).removeprefix("torch.")
    if dtype_name not in _DTYPES:
        raise TypeError(f"Unsupported IPC tensor dtype: {value.dtype}")
    return {
        "kind": "tensor",
        "dtype": dtype_name,
        "shape": list(value.shape),
        "stride": list(value.stride()),
        "frame": frame_index,
    }


def _tensor_bytes(value: torch.Tensor) -> bytes:
    tensor = value.detach().resolve_conj().resolve_neg().to(device="cpu")
    contiguous = tensor.contiguous()
    flat_bytes = contiguous.reshape(-1).view(torch.uint8)
    return flat_bytes.numpy().tobytes()


def _encode_value(
    value: Any,
    frames: list[torch.Tensor],
    tensor_frames: dict[int, int],
) -> dict[str, Any]:
    if torch.is_tensor(value):
        object_id = id(value)
        existing_frame = tensor_frames.get(object_id)
        if existing_frame is not None:
            return {"kind": "tensor_ref", "frame": existing_frame}
        frame_index = len(frames)
        tensor_frames[object_id] = frame_index
        frames.append(value)
        return _tensor_node(value, frame_index)
    if is_dgl_graph(value):
        payload = decompose_dgl_graph(value)
        return {
            "kind": "dgl_homogeneous_graph",
            "payload": _encode_value(payload, frames, tensor_frames),
        }
    if value is None:
        return {"kind": "none"}
    if isinstance(value, bool):
        return {"kind": "bool", "value": value}
    if isinstance(value, int):
        return {"kind": "int", "value": str(value)}
    if isinstance(value, float):
        return {"kind": "float", "value": value.hex()}
    if isinstance(value, str):
        return {"kind": "str", "value": value}
    if isinstance(value, torch.dtype):
        dtype_name = str(value).removeprefix("torch.")
        if dtype_name not in _DTYPES:
            raise TypeError(f"Unsupported IPC dtype value: {value}")
        return {"kind": "torch_dtype", "value": dtype_name}
    if isinstance(value, bytes):
        return {
            "kind": "bytes",
            "value": base64.b64encode(value).decode("ascii"),
        }
    if isinstance(value, io.BytesIO):
        return {
            "kind": "bytes_io",
            "value": base64.b64encode(value.getvalue()).decode("ascii"),
        }
    if isinstance(value, tuple):
        return {
            "kind": "tuple",
            "items": [
                _encode_value(item, frames, tensor_frames) for item in value
            ],
        }
    if isinstance(value, list):
        return {
            "kind": "list",
            "items": [
                _encode_value(item, frames, tensor_frames) for item in value
            ],
        }
    if isinstance(value, dict):
        return {
            "kind": "dict",
            "items": [
                [
                    _encode_key(key),
                    _encode_value(item, frames, tensor_frames),
                ]
                for key, item in value.items()
            ],
        }
    raise TypeError(f"Unsupported IPC value type: {type(value).__name__}")


def send_safe_message(
    send_bytes: Callable[[bytes], None],
    *,
    metadata: dict[str, Any],
    values: dict[str, Any] | None = None,
    prepare_tensor_frames_before_header: bool = False,
) -> None:
    """Send JSON metadata followed by raw tensor frames, never pickle."""
    frames: list[torch.Tensor] = []
    tensor_frames: dict[int, int] = {}
    encoded_values = {
        name: _encode_value(value, frames, tensor_frames)
        for name, value in sorted((values or {}).items())
    }
    envelope = {
        "version": _MESSAGE_VERSION,
        "metadata": metadata,
        "values": encoded_values,
        "frame_count": len(frames),
    }
    header = json.dumps(
        envelope,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    if len(header) > _MAX_HEADER_BYTES:
        raise RuntimeError("IPC message header exceeds the limit")
    prepared_frames = (
        tuple(_tensor_bytes(tensor) for tensor in frames)
        if prepare_tensor_frames_before_header
        else None
    )
    send_bytes(header)
    if prepared_frames is not None:
        for frame in prepared_frames:
            send_bytes(frame)
    else:
        for tensor in frames:
            send_bytes(_tensor_bytes(tensor))


def _tensor_nbytes(dtype: torch.dtype, shape: list[int]) -> int:
    count = math.prod(shape)
    return count * torch.empty((), dtype=dtype).element_size()


def _contiguous_stride(shape: list[int]) -> list[int]:
    stride = [0] * len(shape)
    running = 1
    for index in range(len(shape) - 1, -1, -1):
        stride[index] = running
        running *= max(shape[index], 1)
    return stride


def _non_overlapping_storage_elements(
    shape: list[int], stride: list[int]
) -> int | None:
    if math.prod(shape) == 0:
        return 0
    dimensions = sorted(
        (step, size)
        for size, step in zip(shape, stride, strict=True)
        if size > 1
    )
    storage_elements = 1
    for step, size in dimensions:
        if step < storage_elements:
            return None
        storage_elements += (size - 1) * step
    return storage_elements


def _select_reconstruction_stride(
    dtype: torch.dtype,
    shape: list[int],
    stride: list[int],
) -> list[int]:
    """Keep compact non-overlapping layouts; canonicalize unsafe layouts."""
    contiguous_stride = _contiguous_stride(shape)
    logical_bytes = _tensor_nbytes(dtype, shape)
    storage_elements = _non_overlapping_storage_elements(shape, stride)
    if logical_bytes == 0 or storage_elements is None:
        return contiguous_stride
    storage_bytes = storage_elements * torch.empty((), dtype=dtype).element_size()
    maximum_storage_bytes = min(
        _MAX_TENSOR_BYTES,
        max(
            logical_bytes * _MAX_STRIDED_STORAGE_OVERHEAD_RATIO,
            logical_bytes + _MAX_STRIDED_STORAGE_OVERHEAD_BYTES,
        ),
    )
    return stride if storage_bytes <= maximum_storage_bytes else contiguous_stride


def _decode_value(
    node: Any,
    receive_frame: Callable[[int], bytes],
    consumed_frames: set[int],
    decoded_tensors: dict[int, torch.Tensor],
) -> Any:
    if not isinstance(node, dict) or not isinstance(node.get("kind"), str):
        raise WorkerProtocolError("Malformed value node")
    kind = node["kind"]
    if kind == "tensor":
        if set(node) != {"kind", "dtype", "shape", "stride", "frame"}:
            raise WorkerProtocolError("Malformed tensor node fields")
        dtype_name = node["dtype"]
        shape = node["shape"]
        stride = node["stride"]
        frame_index = node["frame"]
        if dtype_name not in _DTYPES:
            raise WorkerProtocolError(f"Unsupported worker tensor dtype: {dtype_name!r}")
        if (
            not isinstance(shape, list)
            or any(not isinstance(size, int) or size < 0 for size in shape)
        ):
            raise WorkerProtocolError("Malformed worker tensor shape")
        if (
            not isinstance(stride, list)
            or len(stride) != len(shape)
            or any(not isinstance(step, int) or step < 0 for step in stride)
        ):
            raise WorkerProtocolError("Malformed worker tensor stride")
        if not isinstance(frame_index, int) or frame_index < 0:
            raise WorkerProtocolError("Malformed worker tensor frame index")
        if frame_index in consumed_frames:
            raise WorkerProtocolError("Worker tensor frame is referenced more than once")
        if frame_index != len(consumed_frames):
            raise WorkerProtocolError("Worker tensor frames are not in canonical order")
        consumed_frames.add(frame_index)
        dtype = _DTYPES[dtype_name]
        expected_bytes = _tensor_nbytes(dtype, shape)
        if expected_bytes > _MAX_TENSOR_BYTES:
            raise WorkerProtocolError("Worker tensor exceeds the IPC size limit")
        raw = receive_frame(expected_bytes)
        if len(raw) != expected_bytes:
            raise WorkerProtocolError(
                f"Worker tensor byte count mismatch: {len(raw)} != {expected_bytes}"
            )
        reconstruction_stride = _select_reconstruction_stride(
            dtype,
            shape,
            stride,
        )
        if expected_bytes == 0:
            tensor = torch.empty_strided(
                shape,
                reconstruction_stride,
                dtype=dtype,
            )
        else:
            logical = torch.frombuffer(bytearray(raw), dtype=dtype).clone()
            logical = logical.reshape(shape)
            if list(logical.stride()) == reconstruction_stride:
                tensor = logical
            else:
                tensor = torch.empty_strided(
                    shape,
                    reconstruction_stride,
                    dtype=dtype,
                )
                tensor.copy_(logical)
        decoded_tensors[frame_index] = tensor
        return tensor
    if kind == "tensor_ref":
        if set(node) != {"kind", "frame"}:
            raise WorkerProtocolError("Malformed tensor-reference node fields")
        frame_index = node["frame"]
        if not isinstance(frame_index, int) or frame_index < 0:
            raise WorkerProtocolError("Malformed tensor-reference frame index")
        try:
            return decoded_tensors[frame_index]
        except KeyError as error:
            raise WorkerProtocolError(
                "Tensor reference must follow its canonical tensor frame"
            ) from error
    if kind == "dgl_homogeneous_graph":
        if set(node) != {"kind", "payload"}:
            raise WorkerProtocolError("Malformed homogeneous DGL graph node")
        payload = _decode_value(
            node["payload"],
            receive_frame,
            consumed_frames,
            decoded_tensors,
        )
        if not isinstance(payload, dict):
            raise WorkerProtocolError("DGL graph payload must decode to a dictionary")
        try:
            return compose_dgl_graph(payload)
        except (TypeError, ValueError, RuntimeError) as error:
            raise WorkerProtocolError("Invalid homogeneous DGL graph payload") from error
    if kind == "none" and set(node) == {"kind"}:
        return None
    if kind == "bool" and set(node) == {"kind", "value"}:
        if not isinstance(node["value"], bool):
            raise WorkerProtocolError("Malformed worker boolean")
        return node["value"]
    if kind == "int" and set(node) == {"kind", "value"}:
        try:
            return int(node["value"])
        except (TypeError, ValueError) as error:
            raise WorkerProtocolError("Malformed worker integer") from error
    if kind == "float" and set(node) == {"kind", "value"}:
        try:
            return float.fromhex(node["value"])
        except (TypeError, ValueError) as error:
            raise WorkerProtocolError("Malformed worker float") from error
    if kind == "str" and set(node) == {"kind", "value"}:
        if not isinstance(node["value"], str):
            raise WorkerProtocolError("Malformed worker string")
        return node["value"]
    if kind == "torch_dtype" and set(node) == {"kind", "value"}:
        dtype_name = node["value"]
        if not isinstance(dtype_name, str) or dtype_name not in _DTYPES:
            raise WorkerProtocolError("Malformed worker torch dtype")
        return _DTYPES[dtype_name]
    if kind == "bytes" and set(node) == {"kind", "value"}:
        try:
            return base64.b64decode(node["value"], validate=True)
        except (TypeError, ValueError) as error:
            raise WorkerProtocolError("Malformed worker bytes") from error
    if kind == "bytes_io" and set(node) == {"kind", "value"}:
        try:
            return io.BytesIO(base64.b64decode(node["value"], validate=True))
        except (TypeError, ValueError) as error:
            raise WorkerProtocolError("Malformed worker BytesIO value") from error
    if kind in {"tuple", "list"}:
        if set(node) != {"kind", "items"} or not isinstance(node["items"], list):
            raise WorkerProtocolError(f"Malformed worker {kind}")
        items = [
            _decode_value(item, receive_frame, consumed_frames, decoded_tensors)
            for item in node["items"]
        ]
        return tuple(items) if kind == "tuple" else items
    if kind == "dict":
        if set(node) != {"kind", "items"} or not isinstance(node["items"], list):
            raise WorkerProtocolError("Malformed worker dictionary")
        result: dict[Any, Any] = {}
        for pair in node["items"]:
            if not isinstance(pair, list) or len(pair) != 2:
                raise WorkerProtocolError("Malformed worker dictionary item")
            key = _decode_key(pair[0])
            if key in result:
                raise WorkerProtocolError("Worker dictionary contains duplicate keys")
            result[key] = _decode_value(
                pair[1],
                receive_frame,
                consumed_frames,
                decoded_tensors,
            )
        return result
    raise WorkerProtocolError(f"Unsupported worker value kind: {kind!r}")


def receive_safe_message(
    receive_bytes: Callable[..., bytes],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Receive an IPC message without executing sender-controlled pickle."""
    try:
        header = receive_bytes(_MAX_HEADER_BYTES)
    except (EOFError, OSError) as error:
        raise WorkerProtocolError("Unable to receive worker response header") from error
    try:
        envelope = json.loads(
            header.decode("utf-8"),
            parse_constant=_reject_nonstandard_json_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise WorkerProtocolError("Worker response is not valid JSON") from error
    if not isinstance(envelope, dict) or set(envelope) != {
        "version",
        "metadata",
        "values",
        "frame_count",
    }:
        raise WorkerProtocolError("Malformed worker response envelope")
    if envelope["version"] != _MESSAGE_VERSION:
        raise WorkerProtocolError("IPC message protocol version mismatch")
    metadata = envelope["metadata"]
    encoded_values = envelope["values"]
    frame_count = envelope["frame_count"]
    if not isinstance(metadata, dict) or not isinstance(encoded_values, dict):
        raise WorkerProtocolError("Worker response payload must contain dictionaries")
    if not isinstance(frame_count, int) or frame_count < 0:
        raise WorkerProtocolError("Worker response frame count is invalid")

    next_frame = 0

    def receive_frame(expected_bytes: int) -> bytes:
        nonlocal next_frame
        if next_frame >= frame_count:
            raise WorkerProtocolError("Worker omitted a declared tensor frame")
        try:
            frame = receive_bytes(expected_bytes + 1)
        except (EOFError, OSError) as error:
            raise WorkerProtocolError("Unable to receive worker tensor frame") from error
        next_frame += 1
        return frame

    consumed_frames: set[int] = set()
    decoded_tensors: dict[int, torch.Tensor] = {}
    decoded_values: dict[str, Any] = {}
    for name, node in encoded_values.items():
        if not isinstance(name, str):
            raise WorkerProtocolError("Worker response value names must be strings")
        decoded_values[name] = _decode_value(
            node,
            receive_frame,
            consumed_frames,
            decoded_tensors,
        )
    if next_frame != frame_count or consumed_frames != set(range(frame_count)):
        raise WorkerProtocolError("Worker tensor frame manifest is inconsistent")
    return metadata, decoded_values
