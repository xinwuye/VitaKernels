"""Verification and decoding for native performance-result packets."""

from __future__ import annotations

import hmac
import math
import struct
from dataclasses import dataclass
from typing import Any

import torch

from vitakernels.sandbox.ipc import WorkerProtocolError
from vitakernels.evaluation.performance import PerformanceInvocationMode


PACKET_MAGIC = b"SKPERF08"
PACKET_VERSION = 2
MAC_KEY_BYTES = 32
MODE_TOKEN_BYTES = 32
COLLECTION_TOKEN_BYTES = 32
MAX_PERFORMANCE_PACKET_BYTES = 8 * 1024 * 1024 * 1024
_TAG_BYTES = 16
_MASK_64 = (1 << 64) - 1

_DTYPES = {
    "Bool": torch.bool,
    "Byte": torch.uint8,
    "Char": torch.int8,
    "Short": torch.int16,
    "Int": torch.int32,
    "Long": torch.int64,
    "Half": torch.float16,
    "BFloat16": torch.bfloat16,
    "Float": torch.float32,
    "Double": torch.float64,
    "ComplexFloat": torch.complex64,
    "ComplexDouble": torch.complex128,
}
_MODE_BY_CODE = {
    0: PerformanceInvocationMode.WARMUP,
    1: PerformanceInvocationMode.SCORED,
    2: PerformanceInvocationMode.GUARD,
}


@dataclass(frozen=True)
class AttestedPerformanceResult:
    mode: PerformanceInvocationMode
    elapsed_ms: float | None
    output_metadata: Any | None
    frozen_output: Any | None


def _rotate_left(value: int, shift: int) -> int:
    return ((value << shift) | (value >> (64 - shift))) & _MASK_64


def _siphash24(key: bytes, message: bytes) -> bytes:
    if len(key) != 16:
        raise ValueError("SipHash keys must contain 16 bytes")
    key0, key1 = struct.unpack("<QQ", key)
    value0 = 0x736F6D6570736575 ^ key0
    value1 = 0x646F72616E646F6D ^ key1
    value2 = 0x6C7967656E657261 ^ key0
    value3 = 0x7465646279746573 ^ key1

    def sip_round() -> None:
        nonlocal value0, value1, value2, value3
        value0 = (value0 + value1) & _MASK_64
        value1 = _rotate_left(value1, 13) ^ value0
        value0 = _rotate_left(value0, 32)
        value2 = (value2 + value3) & _MASK_64
        value3 = _rotate_left(value3, 16) ^ value2
        value0 = (value0 + value3) & _MASK_64
        value3 = _rotate_left(value3, 21) ^ value0
        value2 = (value2 + value1) & _MASK_64
        value1 = _rotate_left(value1, 17) ^ value2
        value2 = _rotate_left(value2, 32)

    complete_bytes = len(message) - (len(message) % 8)
    for offset in range(0, complete_bytes, 8):
        block = struct.unpack_from("<Q", message, offset)[0]
        value3 ^= block
        sip_round()
        sip_round()
        value0 ^= block

    tail = len(message) << 56
    for index, byte in enumerate(message[complete_bytes:]):
        tail |= byte << (8 * index)
    tail &= _MASK_64
    value3 ^= tail
    sip_round()
    sip_round()
    value0 ^= tail
    value2 ^= 0xFF
    for _ in range(4):
        sip_round()
    return struct.pack("<Q", value0 ^ value1 ^ value2 ^ value3)


def _packet_tag(key: bytes, body: bytes) -> bytes:
    if len(key) != MAC_KEY_BYTES:
        raise ValueError(f"Performance MAC keys must contain {MAC_KEY_BYTES} bytes")
    return _siphash24(key[:16], body) + _siphash24(key[16:], body)


class _Cursor:
    def __init__(self, payload: bytes) -> None:
        self.payload = payload
        self.offset = 0

    @property
    def remaining(self) -> int:
        return len(self.payload) - self.offset

    def take(self, count: int) -> bytes:
        if count < 0 or count > self.remaining:
            raise WorkerProtocolError("Native performance packet is truncated")
        start = self.offset
        self.offset += count
        return self.payload[start : start + count]

    def unpack(self, format_string: str) -> tuple[Any, ...]:
        size = struct.calcsize(format_string)
        return struct.unpack(format_string, self.take(size))

    def u8(self) -> int:
        return self.unpack("<B")[0]

    def u16(self) -> int:
        return self.unpack("<H")[0]

    def u32(self) -> int:
        return self.unpack("<I")[0]

    def u64(self) -> int:
        return self.unpack("<Q")[0]

    def i64(self) -> int:
        return self.unpack("<q")[0]

    def f64(self) -> float:
        return self.unpack("<d")[0]

    def text(self) -> str:
        length = self.u32()
        try:
            return self.take(length).decode("utf-8")
        except UnicodeDecodeError as error:
            raise WorkerProtocolError(
                "Native performance packet contains invalid UTF-8"
            ) from error


def _decode_dictionary_key(cursor: _Cursor) -> Any:
    tag = cursor.u8()
    if tag == 0:
        return None
    if tag == 1:
        value = cursor.u8()
        if value not in {0, 1}:
            raise WorkerProtocolError("Malformed Boolean output dictionary key")
        return bool(value)
    if tag == 2:
        try:
            return int(cursor.text())
        except ValueError as error:
            raise WorkerProtocolError(
                "Malformed integer output dictionary key"
            ) from error
    if tag == 3:
        return cursor.f64()
    if tag == 4:
        return cursor.text()
    if tag == 5:
        return cursor.take(cursor.u64())
    raise WorkerProtocolError("Unsupported output dictionary key tag")


def _decode_tensor(cursor: _Cursor, *, include_values: bool) -> Any:
    dtype_name = cursor.text()
    device_name = cursor.text()
    try:
        dtype = _DTYPES[dtype_name]
    except KeyError as error:
        raise WorkerProtocolError(
            f"Native performance packet uses unsupported dtype {dtype_name!r}"
        ) from error
    rank = cursor.u16()
    shape = [cursor.i64() for _ in range(rank)]
    if any(size < 0 for size in shape):
        raise WorkerProtocolError(
            "Native performance packet has a negative tensor size"
        )
    if not include_values:
        return {
            "kind": "tensor",
            "shape": shape,
            "dtype": dtype_name,
            "device": device_name,
        }

    byte_count = cursor.u64()
    expected_count = math.prod(shape) * torch.empty((), dtype=dtype).element_size()
    if byte_count != expected_count:
        raise WorkerProtocolError(
            "Native performance tensor byte count does not match its shape and dtype"
        )
    raw = cursor.take(byte_count)
    if byte_count == 0:
        return torch.empty(shape, dtype=dtype)
    return torch.frombuffer(bytearray(raw), dtype=dtype).clone().reshape(shape)


def _decode_tree(cursor: _Cursor, *, include_values: bool) -> Any:
    tag = cursor.u8()
    if tag == 0:
        return None if include_values else {"kind": "none"}
    if tag == 1:
        return _decode_tensor(cursor, include_values=include_values)
    if tag == 2:
        item_count = cursor.u32()
        fields: dict[Any, Any] = {}
        for _ in range(item_count):
            key = _decode_dictionary_key(cursor)
            if key in fields:
                raise WorkerProtocolError(
                    "Native performance packet contains duplicate dictionary keys"
                )
            fields[key] = _decode_tree(cursor, include_values=include_values)
        return fields if include_values else {"kind": "dict", "fields": fields}
    if tag in {3, 4}:
        items = [
            _decode_tree(cursor, include_values=include_values)
            for _ in range(cursor.u32())
        ]
        if include_values:
            return tuple(items) if tag == 3 else items
        return {"kind": "tuple" if tag == 3 else "list", "items": items}
    scalar_types = {
        5: "bool",
        6: "int",
        7: "float",
        8: "str",
        9: "bytes",
    }
    if tag not in scalar_types:
        raise WorkerProtocolError("Unsupported native performance output tag")
    if not include_values:
        return {"kind": "scalar", "type": scalar_types[tag]}
    if tag == 5:
        value = cursor.u8()
        if value not in {0, 1}:
            raise WorkerProtocolError("Malformed Boolean output scalar")
        return bool(value)
    if tag == 6:
        try:
            return int(cursor.text())
        except ValueError as error:
            raise WorkerProtocolError("Malformed integer output scalar") from error
    if tag == 7:
        return cursor.f64()
    if tag == 8:
        return cursor.text()
    return cursor.take(cursor.u64())


def decode_performance_packet(
    packet: bytes,
    *,
    mac_key: bytes,
    expected_modes: dict[bytes, PerformanceInvocationMode],
) -> dict[bytes, AttestedPerformanceResult]:
    """Authenticate and decode one complete performance-case result packet."""
    if not isinstance(packet, bytes):
        raise WorkerProtocolError("Native performance result must be a byte string")
    if len(packet) < len(PACKET_MAGIC) + 8 + _TAG_BYTES:
        raise WorkerProtocolError("Native performance result packet is too short")
    body, observed_tag = packet[:-_TAG_BYTES], packet[-_TAG_BYTES:]
    if not hmac.compare_digest(observed_tag, _packet_tag(mac_key, body)):
        raise WorkerProtocolError("Native performance result authentication failed")

    cursor = _Cursor(body)
    if cursor.take(len(PACKET_MAGIC)) != PACKET_MAGIC:
        raise WorkerProtocolError("Native performance packet magic mismatch")
    if cursor.u32() != PACKET_VERSION:
        raise WorkerProtocolError("Native performance packet version mismatch")
    result_count = cursor.u32()
    if result_count != len(expected_modes):
        raise WorkerProtocolError("Native performance packet result count mismatch")

    results: dict[bytes, AttestedPerformanceResult] = {}
    for _ in range(result_count):
        token = cursor.take(MODE_TOKEN_BYTES)
        if token in results:
            raise WorkerProtocolError("Native performance packet repeats a mode token")
        try:
            expected_mode = expected_modes[token]
        except KeyError as error:
            raise WorkerProtocolError(
                "Native performance packet contains an unknown mode token"
            ) from error
        try:
            observed_mode = _MODE_BY_CODE[cursor.u8()]
        except KeyError as error:
            raise WorkerProtocolError(
                "Native performance packet contains an invalid mode code"
            ) from error
        if observed_mode != expected_mode:
            raise WorkerProtocolError("Native performance packet mode mismatch")
        elapsed = cursor.f64()
        payload_length = cursor.u64()
        payload_cursor = _Cursor(cursor.take(payload_length))

        output_metadata: Any | None = None
        frozen_output: Any | None = None
        elapsed_ms: float | None = None
        if observed_mode == PerformanceInvocationMode.WARMUP:
            if elapsed != 0.0 or payload_cursor.remaining != 0:
                raise WorkerProtocolError("Malformed native warm-up result")
        elif observed_mode == PerformanceInvocationMode.SCORED:
            if not math.isfinite(elapsed) or elapsed <= 0.0:
                raise WorkerProtocolError("Native scored duration is invalid")
            elapsed_ms = elapsed
            encoded_window = _decode_tree(payload_cursor, include_values=False)
            if (
                not isinstance(encoded_window, dict)
                or encoded_window.get("kind") != "list"
                or not isinstance(encoded_window.get("items"), list)
                or not encoded_window["items"]
            ):
                raise WorkerProtocolError(
                    "Native scored payload is not a non-empty metadata window"
                )
            output_metadata = encoded_window["items"]
        else:
            if elapsed != 0.0:
                raise WorkerProtocolError("Malformed native guard duration")
            frozen_output = _decode_tree(payload_cursor, include_values=True)
        if payload_cursor.remaining != 0:
            raise WorkerProtocolError("Native performance payload has trailing bytes")
        results[token] = AttestedPerformanceResult(
            mode=observed_mode,
            elapsed_ms=elapsed_ms,
            output_metadata=output_metadata,
            frozen_output=frozen_output,
        )

    if cursor.remaining != 0 or set(results) != set(expected_modes):
        raise WorkerProtocolError("Native performance packet manifest is inconsistent")
    return results
