"""Safetensors header inspection and HTTP Range manifest diffing."""

from __future__ import annotations

import json
import math
import re
import struct
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

MAX_HEADER_BYTES = 16 * 1024 * 1024
DEFAULT_TIMEOUT_SECONDS = 20.0

DTYPE_ELEMENT_BYTES: dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E5M2": 1,
    "F8_E4M3": 1,
    "F8_E8M0": 1,
    "U16": 2,
    "I16": 2,
    "F16": 2,
    "BF16": 2,
    "U32": 4,
    "I32": 4,
    "F32": 4,
    "U64": 8,
    "I64": 8,
    "F64": 8,
    "C64": 8,
}

_CONTENT_RANGE_RE = re.compile(r"^bytes\s+(\d+)-(\d+)/(\d+|\*)$", re.IGNORECASE)


class SafetensorsError(Exception):
    """Base error for safetensors inspection failures."""

    def __init__(self, message: str, *, code: str = "safetensors_error") -> None:
        super().__init__(message)
        self.code = code


class HeaderTooLargeError(SafetensorsError):
    """Raised when a safetensors header exceeds MAX_HEADER_BYTES."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="header_too_large")


class InvalidSafetensorsError(SafetensorsError):
    """Raised when a safetensors header cannot be parsed cleanly."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="invalid_safetensors")


class RemoteFetchError(SafetensorsError):
    """Raised when an HTTP Range request fails."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="remote_fetch_error")


class TensorMeta(BaseModel):
    """Metadata for one tensor entry inside a safetensors header."""

    dtype: str
    shape: list[int]
    data_offsets: tuple[int, int]
    num_elements: int
    byte_length: int


class ValidationIssue(BaseModel):
    """Structural or offset consistency issue found in a manifest."""

    code: str
    severity: Literal["error", "warning"]
    tensor: str | None = None
    detail: str


class SafetensorsManifest(BaseModel):
    """Parsed safetensors header manifest and validation findings."""

    source: str
    source_type: Literal["file", "http"]
    shard_size: int | None
    header_size: int
    bytes_transferred: int
    range_supported: bool | None = None
    metadata: dict[str, str] = Field(default_factory=dict)
    tensors: dict[str, TensorMeta] = Field(default_factory=dict)
    tensor_count: int
    total_tensor_bytes: int
    issues: list[ValidationIssue] = Field(default_factory=list)
    valid: bool


class TensorDelta(BaseModel):
    """Per-tensor difference between base and target manifests."""

    name: str
    old_dtype: str
    new_dtype: str
    old_shape: list[int]
    new_shape: list[int]
    old_bytes: int
    new_bytes: int
    byte_delta: int
    old_offsets: tuple[int, int]
    new_offsets: tuple[int, int]
    changed_fields: list[str]


class OffsetShift(BaseModel):
    """Tensor whose dtype, shape, and byte size stayed equal while offsets moved."""

    name: str
    old_offsets: tuple[int, int]
    new_offsets: tuple[int, int]
    offset_delta: int


class ManifestDiff(BaseModel):
    """Zero-weight manifest diff between two safetensors artifacts."""

    base_source: str
    target_source: str
    bytes_transferred: int
    base_bytes_transferred: int
    target_bytes_transferred: int
    base_shard_size: int | None
    target_shard_size: int | None
    base_tensor_count: int
    target_tensor_count: int
    identical: list[str] = Field(default_factory=list)
    modified: list[TensorDelta] = Field(default_factory=list)
    added: dict[str, TensorMeta] = Field(default_factory=dict)
    removed: dict[str, TensorMeta] = Field(default_factory=dict)
    offset_shifted: list[OffsetShift] = Field(default_factory=list)
    metadata_diff: dict[str, dict[str, str | None]] = Field(default_factory=dict)
    base_valid: bool
    target_valid: bool


def _is_http_url(source: str) -> bool:
    parsed = urllib.parse.urlparse(source)
    return parsed.scheme.lower() in {"http", "https"}


def _read_bounded(stream: Any, exact_bytes: int) -> bytes:
    chunks: list[bytes] = []
    remaining = exact_bytes
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _parse_content_range_total(header_value: str | None) -> int | None:
    if not header_value:
        return None
    match = _CONTENT_RANGE_RE.match(header_value.strip())
    if not match:
        return None
    total_token = match.group(3)
    if total_token == "*":
        return None
    return int(total_token)


def _fetch_http_range(
    url: str,
    start: int,
    end: int,
    *,
    timeout: float,
) -> tuple[bytes, int | None, bool, int]:
    expected = end - start + 1
    req = urllib.request.Request(
        url,
        headers={
            "Range": f"bytes={start}-{end}",
            "Accept-Encoding": "identity",
            "User-Agent": "artifact-xray/0.1.0",
        },
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = getattr(resp, "status", resp.getcode())
            if status == 206:
                total_size = _parse_content_range_total(resp.headers.get("Content-Range"))
                data = _read_bounded(resp, expected)
                if len(data) != expected:
                    raise RemoteFetchError(
                        f"Short HTTP 206 range response for bytes={start}-{end}: got {len(data)}"
                    )
                return data, total_size, True, len(data)

            if status == 200:
                cl_header = resp.headers.get("Content-Length")
                total_size = int(cl_header) if cl_header and cl_header.isdigit() else None
                prefix = _read_bounded(resp, start) if start > 0 else b""
                data = _read_bounded(resp, expected)
                bytes_read = len(prefix) + len(data)
                if len(data) != expected:
                    raise RemoteFetchError(
                        f"Short HTTP 200 response for bytes={start}-{end}: got {len(data)}"
                    )
                return data, total_size, False, bytes_read

            raise RemoteFetchError(f"Unexpected HTTP status {status} for {url}")
    except urllib.error.HTTPError as exc:
        raise RemoteFetchError(f"HTTP {exc.code} fetching {url}: {exc.reason}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise RemoteFetchError(f"Network error fetching {url}: {exc}") from exc


def _read_header_from_http(
    url: str,
    *,
    max_header_bytes: int,
    timeout: float,
) -> tuple[int, bytes, int | None, bool, int]:
    len_bytes, shard_size, range_supported_1, read_1 = _fetch_http_range(
        url, 0, 7, timeout=timeout
    )
    if len(len_bytes) != 8:
        raise InvalidSafetensorsError("Safetensors prefix must be 8 bytes")
    header_size = struct.unpack("<Q", len_bytes)[0]

    if header_size > max_header_bytes:
        raise HeaderTooLargeError(
            f"Declared header size {header_size} exceeds limit {max_header_bytes} bytes"
        )
    if header_size < 2:
        raise InvalidSafetensorsError(
            f"Declared header size {header_size} is too small for JSON"
        )
    if shard_size is not None and 8 + header_size > shard_size:
        raise InvalidSafetensorsError(
            f"Declared header size {header_size} exceeds shard size {shard_size}"
        )

    header_bytes, shard_size_2, range_supported_2, read_2 = _fetch_http_range(
        url,
        8,
        8 + header_size - 1,
        timeout=timeout,
    )
    final_shard_size = shard_size_2 if shard_size_2 is not None else shard_size
    final_range = range_supported_1 and range_supported_2
    return header_size, header_bytes, final_shard_size, final_range, read_1 + read_2


def _read_header_from_file(
    path: Path,
    *,
    max_header_bytes: int,
) -> tuple[int, bytes, int, int]:
    if not path.exists():
        raise InvalidSafetensorsError(f"File not found: {path}")
    if not path.is_file():
        raise InvalidSafetensorsError(f"Not a regular file: {path}")

    shard_size = path.stat().st_size
    if shard_size < 8:
        raise InvalidSafetensorsError(
            f"File is too small ({shard_size} bytes) to contain a safetensors header"
        )

    with path.open("rb") as handle:
        len_bytes = handle.read(8)
        if len(len_bytes) != 8:
            raise InvalidSafetensorsError("Failed to read 8-byte header length")
        header_size = struct.unpack("<Q", len_bytes)[0]
        if header_size > max_header_bytes:
            raise HeaderTooLargeError(
                f"Declared header size {header_size} exceeds limit {max_header_bytes} bytes"
            )
        if header_size < 2:
            raise InvalidSafetensorsError(
                f"Declared header size {header_size} is too small for JSON"
            )
        if 8 + header_size > shard_size:
            raise InvalidSafetensorsError(
                f"Declared header size {header_size} exceeds shard size {shard_size}"
            )
        header_bytes = handle.read(header_size)
        if len(header_bytes) != header_size:
            raise InvalidSafetensorsError(
                f"Short read for header: expected {header_size}, got {len(header_bytes)}"
            )

    return header_size, header_bytes, shard_size, 8 + header_size


def _validate_manifest_payload(
    raw_obj: Any,
    *,
    header_size: int,
    shard_size: int | None,
) -> tuple[dict[str, str], dict[str, TensorMeta], list[ValidationIssue]]:
    if not isinstance(raw_obj, dict):
        raise InvalidSafetensorsError("Safetensors JSON header must be a JSON object")

    issues: list[ValidationIssue] = []
    metadata: dict[str, str] = {}
    tensors: dict[str, TensorMeta] = {}
    ordered_slices: list[tuple[int, int, str]] = []
    data_start = 8 + header_size

    for key, val in raw_obj.items():
        if key == "__metadata__":
            if not isinstance(val, dict):
                issues.append(
                    ValidationIssue(
                        code="invalid_metadata",
                        severity="error",
                        detail="__metadata__ must be a JSON object of string pairs",
                    )
                )
            else:
                for mk, mv in val.items():
                    metadata[str(mk)] = str(mv)
            continue

        if not isinstance(val, dict):
            issues.append(
                ValidationIssue(
                    code="invalid_tensor_entry",
                    severity="error",
                    tensor=str(key),
                    detail="Tensor entry must be a JSON object",
                )
            )
            continue

        dtype = val.get("dtype")
        shape = val.get("shape")
        offsets = val.get("data_offsets")

        if not isinstance(dtype, str):
            issues.append(
                ValidationIssue(
                    code="invalid_dtype",
                    severity="error",
                    tensor=key,
                    detail="Tensor dtype must be a string",
                )
            )
            continue

        if not isinstance(shape, list) or any(
            not isinstance(dim, int) or isinstance(dim, bool) or dim < 0 for dim in shape
        ):
            issues.append(
                ValidationIssue(
                    code="invalid_shape",
                    severity="error",
                    tensor=key,
                    detail="Tensor shape must be a list of non-negative integers",
                )
            )
            continue

        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or any(not isinstance(off, int) or isinstance(off, bool) for off in offsets)
        ):
            issues.append(
                ValidationIssue(
                    code="invalid_offsets",
                    severity="error",
                    tensor=key,
                    detail="data_offsets must be a 2-element integer list",
                )
            )
            continue

        begin, end = offsets[0], offsets[1]
        num_elements = math.prod(shape)
        byte_length = max(0, end - begin)

        tensors[key] = TensorMeta(
            dtype=dtype,
            shape=shape,
            data_offsets=(begin, end),
            num_elements=num_elements,
            byte_length=byte_length,
        )

        if begin < 0 or end < 0:
            issues.append(
                ValidationIssue(
                    code="negative_offset",
                    severity="error",
                    tensor=key,
                    detail=f"Negative data_offsets [{begin}, {end}]",
                )
            )
            continue

        if begin > end:
            issues.append(
                ValidationIssue(
                    code="inverted_offsets",
                    severity="error",
                    tensor=key,
                    detail=f"Start offset {begin} exceeds end offset {end}",
                )
            )
            continue

        elem_bytes = DTYPE_ELEMENT_BYTES.get(dtype)
        if elem_bytes is None:
            issues.append(
                ValidationIssue(
                    code="unknown_dtype",
                    severity="error",
                    tensor=key,
                    detail=f"Unsupported or unknown dtype {dtype}",
                )
            )
        else:
            expected_bytes = num_elements * elem_bytes
            if byte_length != expected_bytes:
                issues.append(
                    ValidationIssue(
                        code="byte_size_mismatch",
                        severity="error",
                        tensor=key,
                        detail=(
                            f"Slice length {byte_length} disagrees with "
                            f"shape {shape} and dtype {dtype} ({expected_bytes} bytes)"
                        ),
                    )
                )

        if shard_size is not None and data_start + end > shard_size:
            issues.append(
                ValidationIssue(
                    code="offset_out_of_bounds",
                    severity="error",
                    tensor=key,
                    detail=(
                        f"Tensor end {data_start + end} exceeds shard size {shard_size}"
                    ),
                )
            )

        ordered_slices.append((begin, end, key))

    ordered_slices.sort(key=lambda item: (item[0], item[1], item[2]))
    prev_end = 0
    prev_name: str | None = None
    for idx, (begin, end, name) in enumerate(ordered_slices):
        if idx == 0:
            if begin > 0:
                issues.append(
                    ValidationIssue(
                        code="leading_offset_gap",
                        severity="warning",
                        tensor=name,
                        detail=f"First tensor begins at offset {begin} instead of 0",
                    )
                )
            prev_end = end
            prev_name = name
            continue

        if begin < prev_end:
            issues.append(
                ValidationIssue(
                    code="overlapping_offsets",
                    severity="error",
                    tensor=name,
                    detail=(
                        f"Tensor {name} [{begin}, {end}] overlaps "
                        f"prior tensor {prev_name} ending at {prev_end}"
                    ),
                )
            )
        elif begin > prev_end:
            issues.append(
                ValidationIssue(
                    code="non_contiguous_gap",
                    severity="warning",
                    tensor=name,
                    detail=(
                        f"Unindexed {begin - prev_end}-byte gap before {name} "
                        f"(after {prev_name} at {prev_end})"
                    ),
                )
            )

        if end > prev_end:
            prev_end = end
            prev_name = name

    return metadata, tensors, issues


def inspect_safetensors(
    source: str | Path,
    *,
    max_header_bytes: int = MAX_HEADER_BYTES,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> SafetensorsManifest:
    """Inspect a local or HTTP/HTTPS safetensors file without reading weight bodies."""
    source_str = str(source)
    if _is_http_url(source_str):
        source_type: Literal["file", "http"] = "http"
        header_size, header_bytes, shard_size, range_supported, bytes_transferred = (
            _read_header_from_http(
                source_str,
                max_header_bytes=max_header_bytes,
                timeout=timeout,
            )
        )
    else:
        source_type = "file"
        range_supported = None
        header_size, header_bytes, shard_size, bytes_transferred = _read_header_from_file(
            Path(source_str),
            max_header_bytes=max_header_bytes,
        )

    try:
        decoded = header_bytes.decode("utf-8")
        raw_obj = json.loads(decoded)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise InvalidSafetensorsError(f"Malformed safetensors JSON header: {exc}") from exc

    metadata, tensors, issues = _validate_manifest_payload(
        raw_obj,
        header_size=header_size,
        shard_size=shard_size,
    )
    total_tensor_bytes = sum(t.byte_length for t in tensors.values())
    has_errors = any(issue.severity == "error" for issue in issues)

    return SafetensorsManifest(
        source=source_str,
        source_type=source_type,
        shard_size=shard_size,
        header_size=header_size,
        bytes_transferred=bytes_transferred,
        range_supported=range_supported,
        metadata=metadata,
        tensors=tensors,
        tensor_count=len(tensors),
        total_tensor_bytes=total_tensor_bytes,
        issues=issues,
        valid=not has_errors,
    )


def diff_manifests(
    base: SafetensorsManifest | str | Path,
    target: SafetensorsManifest | str | Path,
    *,
    max_header_bytes: int = MAX_HEADER_BYTES,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> ManifestDiff:
    """Compare two safetensors manifests or sources without downloading weights."""
    base_manifest = (
        base
        if isinstance(base, SafetensorsManifest)
        else inspect_safetensors(base, max_header_bytes=max_header_bytes, timeout=timeout)
    )
    target_manifest = (
        target
        if isinstance(target, SafetensorsManifest)
        else inspect_safetensors(target, max_header_bytes=max_header_bytes, timeout=timeout)
    )

    base_keys = set(base_manifest.tensors)
    target_keys = set(target_manifest.tensors)
    common_keys = sorted(base_keys & target_keys)

    identical: list[str] = []
    modified: list[TensorDelta] = []
    offset_shifted: list[OffsetShift] = []

    for name in common_keys:
        bt = base_manifest.tensors[name]
        tt = target_manifest.tensors[name]
        changed: list[str] = []
        if bt.dtype != tt.dtype:
            changed.append("dtype")
        if bt.shape != tt.shape:
            changed.append("shape")
        if bt.byte_length != tt.byte_length:
            changed.append("byte_length")

        if changed:
            modified.append(
                TensorDelta(
                    name=name,
                    old_dtype=bt.dtype,
                    new_dtype=tt.dtype,
                    old_shape=bt.shape,
                    new_shape=tt.shape,
                    old_bytes=bt.byte_length,
                    new_bytes=tt.byte_length,
                    byte_delta=tt.byte_length - bt.byte_length,
                    old_offsets=bt.data_offsets,
                    new_offsets=tt.data_offsets,
                    changed_fields=changed,
                )
            )
        else:
            identical.append(name)
            if bt.data_offsets != tt.data_offsets:
                offset_shifted.append(
                    OffsetShift(
                        name=name,
                        old_offsets=bt.data_offsets,
                        new_offsets=tt.data_offsets,
                        offset_delta=tt.data_offsets[0] - bt.data_offsets[0],
                    )
                )

    added = {k: target_manifest.tensors[k] for k in sorted(target_keys - base_keys)}
    removed = {k: base_manifest.tensors[k] for k in sorted(base_keys - target_keys)}

    metadata_diff: dict[str, dict[str, str | None]] = {}
    all_meta_keys = sorted(set(base_manifest.metadata) | set(target_manifest.metadata))
    for mk in all_meta_keys:
        bv = base_manifest.metadata.get(mk)
        tv = target_manifest.metadata.get(mk)
        if bv != tv:
            metadata_diff[mk] = {"old": bv, "new": tv}

    return ManifestDiff(
        base_source=base_manifest.source,
        target_source=target_manifest.source,
        bytes_transferred=base_manifest.bytes_transferred + target_manifest.bytes_transferred,
        base_bytes_transferred=base_manifest.bytes_transferred,
        target_bytes_transferred=target_manifest.bytes_transferred,
        base_shard_size=base_manifest.shard_size,
        target_shard_size=target_manifest.shard_size,
        base_tensor_count=base_manifest.tensor_count,
        target_tensor_count=target_manifest.tensor_count,
        identical=identical,
        modified=modified,
        added=added,
        removed=removed,
        offset_shifted=offset_shifted,
        metadata_diff=metadata_diff,
        base_valid=base_manifest.valid,
        target_valid=target_manifest.valid,
    )
