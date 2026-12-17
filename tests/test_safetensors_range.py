"""Tests for safetensors HTTP Range inspection, diffing, and safety guards."""

from __future__ import annotations

import json
import re
import struct
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from artifact_xray.cli import main as cli_main
from artifact_xray.safetensors import (
    HeaderTooLargeError,
    diff_manifests,
    inspect_safetensors,
)

_RANGE_RE = re.compile(r"^bytes=(\d+)-(\d+)$")


def _write_sparse_safetensors(
    path: Path,
    header_obj: dict[str, Any],
    *,
    total_size: int | None = None,
    declared_header_len: int | None = None,
) -> Path:
    header_bytes = json.dumps(header_obj, separators=(",", ":")).encode("utf-8")
    hdr_len = len(header_bytes) if declared_header_len is None else declared_header_len

    max_data_end = 0
    for key, val in header_obj.items():
        if key == "__metadata__":
            continue
        offsets = val.get("data_offsets", [0, 0])
        if len(offsets) == 2 and offsets[1] > max_data_end:
            max_data_end = offsets[1]

    target_size = total_size if total_size is not None else (8 + len(header_bytes) + max_data_end)
    with path.open("wb") as handle:
        handle.write(struct.pack("<Q", hdr_len))
        handle.write(header_bytes)
        if target_size > 8 + len(header_bytes):
            handle.seek(target_size - 1)
            handle.write(b"\x00")
    return path


class _RangeHTTPServer(ThreadingHTTPServer):
    def __init__(self, root: Path) -> None:
        self.root = root
        self._lock = threading.Lock()
        self.bytes_sent = 0
        self.requests: list[tuple[str, str | None]] = []
        super().__init__(("127.0.0.1", 0), _RangeRequestHandler)


class _RangeRequestHandler(BaseHTTPRequestHandler):
    server: _RangeHTTPServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def do_GET(self) -> None:  # noqa: N802
        rel = self.path.lstrip("/").split("?", 1)[0]
        target = (self.server.root / rel).resolve()
        if not target.is_file() or self.server.root.resolve() not in target.parents:
            self.send_error(404, "Not Found")
            return

        file_size = target.stat().st_size
        range_hdr = self.headers.get("Range")

        if range_hdr:
            match = _RANGE_RE.match(range_hdr.strip())
            if not match:
                self.send_error(416, "Invalid Range")
                return
            start = int(match.group(1))
            end = min(int(match.group(2)), file_size - 1)
            if start > end or start >= file_size:
                self.send_error(416, "Range Not Satisfiable")
                return
            length = end - start + 1
            with target.open("rb") as handle:
                handle.seek(start)
                chunk = handle.read(length)
            with self.server._lock:
                self.server.requests.append((rel, range_hdr))
                self.server.bytes_sent += len(chunk)
            self.send_response(206)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
            self.send_header("Content-Length", str(len(chunk)))
            self.end_headers()
            self.wfile.write(chunk)
            return

        payload = target.read_bytes()
        with self.server._lock:
            self.server.requests.append((rel, range_hdr))
            self.server.bytes_sent += len(payload)
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


@pytest.fixture()
def range_server(tmp_path: Path):
    base_header = {
        "__metadata__": {"format": "pt", "step": "100"},
        "embed.weight": {
            "dtype": "F16",
            "shape": [256, 512],
            "data_offsets": [0, 262144],
        },
        "layers.0.q_proj.weight": {
            "dtype": "F16",
            "shape": [256, 1024],
            "data_offsets": [262144, 786432],
        },
        "layers.0.mlp.down_proj.weight": {
            "dtype": "F16",
            "shape": [512, 1280],
            "data_offsets": [786432, 2097152],
        },
    }
    target_header = {
        "__metadata__": {"format": "pt", "step": "200"},
        "embed.weight": {
            "dtype": "F16",
            "shape": [256, 512],
            "data_offsets": [0, 262144],
        },
        "layers.0.q_proj.weight": {
            "dtype": "F16",
            "shape": [256, 1280],
            "data_offsets": [262144, 917504],
        },
        "layers.0.mlp.down_proj.weight": {
            "dtype": "F16",
            "shape": [512, 1280],
            "data_offsets": [917504, 2228224],
        },
        "layers.0.extra_row.weight": {
            "dtype": "F16",
            "shape": [1, 1280],
            "data_offsets": [2228224, 2230784],
        },
    }
    overlap_header = {
        "tensor.a": {
            "dtype": "F16",
            "shape": [16, 16],
            "data_offsets": [0, 512],
        },
        "tensor.b": {
            "dtype": "F16",
            "shape": [16, 16],
            "data_offsets": [256, 768],
        },
    }

    _write_sparse_safetensors(tmp_path / "base.safetensors", base_header)
    _write_sparse_safetensors(tmp_path / "target.safetensors", target_header)
    _write_sparse_safetensors(
        tmp_path / "overlap.safetensors",
        overlap_header,
        total_size=2 * 1024 * 1024,
    )
    _write_sparse_safetensors(
        tmp_path / "header_bomb.safetensors",
        {"tiny": {"dtype": "F16", "shape": [2, 2], "data_offsets": [0, 8]}},
        total_size=2 * 1024 * 1024,
        declared_header_len=32 * 1024 * 1024,
    )

    server = _RangeHTTPServer(tmp_path)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server, f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()


def test_http_range_inspect_and_diff_under_4kb(range_server) -> None:
    server, base_url = range_server

    manifest = inspect_safetensors(f"{base_url}/base.safetensors")
    assert manifest.valid is True
    assert manifest.range_supported is True
    assert manifest.shard_size is not None and manifest.shard_size > 2_000_000
    assert manifest.bytes_transferred < 1024
    assert server.bytes_sent == manifest.bytes_transferred
    assert server.bytes_sent < 1024
    assert manifest.tensor_count == 3

    server.bytes_sent = 0
    server.requests.clear()

    diff = diff_manifests(f"{base_url}/base.safetensors", f"{base_url}/target.safetensors")
    assert diff.base_valid is True
    assert diff.target_valid is True
    assert diff.bytes_transferred < 4096
    assert server.bytes_sent == diff.bytes_transferred
    assert server.bytes_sent < 4096
    assert diff.identical == ["embed.weight", "layers.0.mlp.down_proj.weight"]
    assert [m.name for m in diff.modified] == ["layers.0.q_proj.weight"]
    mod = diff.modified[0]
    assert mod.old_shape == [256, 1024]
    assert mod.new_shape == [256, 1280]
    assert mod.byte_delta == 131072
    assert list(diff.added.keys()) == ["layers.0.extra_row.weight"]
    assert diff.removed == {}
    assert [s.name for s in diff.offset_shifted] == ["layers.0.mlp.down_proj.weight"]
    assert diff.offset_shifted[0].offset_delta == 131072
    assert diff.metadata_diff == {"step": {"old": "100", "new": "200"}}


def test_http_range_detects_overlapping_offsets(range_server, capsys) -> None:
    server, base_url = range_server
    exit_code = cli_main(["inspect", f"{base_url}/overlap.safetensors", "--json"])
    assert exit_code == 1
    assert server.bytes_sent < 4096

    payload = json.loads(capsys.readouterr().out)
    assert payload["valid"] is False
    assert payload["bytes_transferred"] < 4096
    codes = [issue["code"] for issue in payload["issues"]]
    assert "overlapping_offsets" in codes


def test_http_range_rejects_oversized_header_after_8_bytes(range_server, capsys) -> None:
    server, base_url = range_server

    with pytest.raises(HeaderTooLargeError):
        inspect_safetensors(f"{base_url}/header_bomb.safetensors")

    assert server.bytes_sent == 8
    assert len(server.requests) == 1
    assert server.requests[0][1] == "bytes=0-7"

    server.bytes_sent = 0
    server.requests.clear()
    exit_code = cli_main(["inspect", f"{base_url}/header_bomb.safetensors", "--json"])
    assert exit_code == 2
    assert server.bytes_sent == 8
    err_payload = json.loads(capsys.readouterr().out)
    assert err_payload["code"] == "header_too_large"


def test_local_offset_and_shape_validation(tmp_path: Path) -> None:
    bad_path = tmp_path / "bad_shape.safetensors"
    _write_sparse_safetensors(
        bad_path,
        {
            "neg": {"dtype": "F32", "shape": [2], "data_offsets": [-4, 4]},
            "mismatch": {"dtype": "F32", "shape": [4], "data_offsets": [0, 8]},
        },
        total_size=4096,
    )
    manifest = inspect_safetensors(bad_path)
    assert manifest.valid is False
    codes = {issue.code for issue in manifest.issues}
    assert "negative_offset" in codes
    assert "byte_size_mismatch" in codes
