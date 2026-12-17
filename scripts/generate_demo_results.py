"""Generate deterministic synthetic fixtures and save real artifact-xray outputs."""

from __future__ import annotations

import contextlib
import io
import json
import re
import stat
import struct
import tarfile
import tempfile
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from artifact_xray import (
    MAX_HEADER_BYTES,
    HeaderTooLargeError,
    check_archive,
    diff_manifests,
    inspect_safetensors,
    scan_pickle,
)

ROOT = Path(__file__).resolve().parent.parent
RESULTS_PATH = ROOT / "results" / "demo_xray.json"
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
    max_end = max(
        (v["data_offsets"][1] for k, v in header_obj.items() if k != "__metadata__"),
        default=0,
    )
    target_size = total_size if total_size is not None else (8 + len(header_bytes) + max_end)
    with path.open("wb") as handle:
        handle.write(struct.pack("<Q", hdr_len))
        handle.write(header_bytes)
        if target_size > 8 + len(header_bytes):
            handle.seek(target_size - 1)
            handle.write(b"\x00")
    return path


class _DemoRangeServer(ThreadingHTTPServer):
    def __init__(self, root: Path) -> None:
        self.root = root
        self._lock = threading.Lock()
        self.bytes_sent = 0
        self.requests: list[dict[str, str | int | None]] = []
        super().__init__(("127.0.0.1", 0), _DemoRangeHandler)


class _DemoRangeHandler(BaseHTTPRequestHandler):
    server: _DemoRangeServer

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
        if not range_hdr:
            self.send_error(400, "Range required")
            return
        match = _RANGE_RE.match(range_hdr.strip())
        if not match:
            self.send_error(416, "Invalid Range")
            return
        start = int(match.group(1))
        end = min(int(match.group(2)), file_size - 1)
        with target.open("rb") as handle:
            handle.seek(start)
            chunk = handle.read(end - start + 1)

        with self.server._lock:
            self.server.bytes_sent += len(chunk)
            self.server.requests.append({"file": rel, "range": range_hdr, "bytes": len(chunk)})
        self.send_response(206)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
        self.send_header("Content-Length", str(len(chunk)))
        self.end_headers()
        self.wfile.write(chunk)


def _build_stack_global_ops(module: str, name: str) -> bytes:
    mod_b = module.encode("utf-8")
    name_b = name.encode("utf-8")
    return (
        b"\x8c"
        + struct.pack("B", len(mod_b))
        + mod_b
        + b"\x8c"
        + struct.pack("B", len(name_b))
        + name_b
        + b"\x93\x29\x52"
    )


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp_str:
        tmp = Path(tmp_str)

        base_header = {
            "__metadata__": {"format": "pt", "revision": "v1"},
            "embed.weight": {"dtype": "F16", "shape": [256, 512], "data_offsets": [0, 262144]},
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
            "__metadata__": {"format": "pt", "revision": "v2"},
            "embed.weight": {"dtype": "F16", "shape": [256, 512], "data_offsets": [0, 262144]},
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
            "layers.0.attn.weight": {
                "dtype": "F16",
                "shape": [16, 16],
                "data_offsets": [0, 512],
            },
            "layers.0.gate.weight": {
                "dtype": "F16",
                "shape": [16, 16],
                "data_offsets": [256, 768],
            },
        }

        _write_sparse_safetensors(tmp / "base.safetensors", base_header)
        _write_sparse_safetensors(tmp / "target.safetensors", target_header)
        _write_sparse_safetensors(
            tmp / "overlap.safetensors", overlap_header, total_size=2 * 1024 * 1024
        )
        _write_sparse_safetensors(
            tmp / "header_bomb.safetensors",
            {"tiny": {"dtype": "F16", "shape": [2, 2], "data_offsets": [0, 8]}},
            total_size=2 * 1024 * 1024,
            declared_header_len=32 * 1024 * 1024,
        )

        # Synthetic PyTorch zip container with benign + 3 categorized globals
        pt_path = tmp / "adapter_checkpoint.pt"
        pkl_payload = (
            b"\x80\x04"
            b"\x8c\x0bcollections\x8c\x0bOrderedDict\x93\x29\x520"
            b"\x8c\x05torch\x8c\x0cFloatStorage\x930"
            + _build_stack_global_ops("os", "system")
            + b"0"
            + _build_stack_global_ops("socket", "socket")
            + b"0"
            + _build_stack_global_ops("builtins", "eval")
            + b"0."
        )
        with zipfile.ZipFile(pt_path, "w") as zf:
            zf.writestr("archive/version", "3\n")
            zf.writestr("archive/data.pkl", pkl_payload)
            zf.writestr("archive/data/0", b"\x00" * 128)

        # Synthetic archive fixture combining traversal, symlink escape, dup, and ratio bomb
        arc_path = tmp / "model_bundle.tar"
        with tarfile.open(arc_path, "w") as tf:
            p1 = tarfile.TarInfo("../escape_script.sh")
            p1.size = 4
            tf.addfile(p1, io.BytesIO(b"noop"))

            p2 = tarfile.TarInfo("sub/link_out")
            p2.type = tarfile.SYMTYPE
            p2.linkname = "../../etc/passwd"
            tf.addfile(p2)

            p3 = tarfile.TarInfo("weights.json")
            p3.size = 2
            tf.addfile(p3, io.BytesIO(b"{}"))

            p4 = tarfile.TarInfo("./weights.json")
            p4.size = 2
            tf.addfile(p4, io.BytesIO(b"{}"))

        zip_bomb_path = tmp / "payload_layer.zip"
        with zipfile.ZipFile(zip_bomb_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("../../outside.txt", "escape")
            sym = zipfile.ZipInfo("pkg/link")
            sym.create_system = 3
            sym.external_attr = (stat.S_IFLNK | 0o777) << 16
            zf.writestr(sym, "../../secret.key")
            zf.writestr("zeros_blob.bin", b"\x00" * (1024 * 1024))

        server = _DemoRangeServer(tmp)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url_base = f"http://127.0.0.1:{server.server_port}"

            server.bytes_sent = 0
            server.requests.clear()
            base_manifest = inspect_safetensors(f"{url_base}/base.safetensors")
            base_http_trace = {
                "server_bytes_sent": server.bytes_sent,
                "requests": list(server.requests),
            }

            server.bytes_sent = 0
            server.requests.clear()
            diff_report = diff_manifests(
                f"{url_base}/base.safetensors",
                f"{url_base}/target.safetensors",
            )
            diff_http_trace = {
                "server_bytes_sent": server.bytes_sent,
                "requests": list(server.requests),
            }

            server.bytes_sent = 0
            server.requests.clear()
            overlap_manifest = inspect_safetensors(f"{url_base}/overlap.safetensors")
            overlap_http_trace = {
                "server_bytes_sent": server.bytes_sent,
                "requests": list(server.requests),
            }

            server.bytes_sent = 0
            server.requests.clear()
            try:
                inspect_safetensors(f"{url_base}/header_bomb.safetensors")
                bomb_guard: dict[str, Any] = {"rejected": False}
            except HeaderTooLargeError as exc:
                bomb_guard = {
                    "rejected": True,
                    "code": exc.code,
                    "detail": str(exc),
                    "limit_bytes": MAX_HEADER_BYTES,
                    "server_bytes_sent": server.bytes_sent,
                    "requests": list(server.requests),
                }
        finally:
            server.shutdown()
            server.server_close()

        with contextlib.chdir(tmp):
            pickle_report = scan_pickle("adapter_checkpoint.pt")
            tar_report = check_archive("model_bundle.tar")
            zip_report = check_archive("payload_layer.zip")

    payload = {
        "fixture_type": "deterministic-synthetic-suite",
        "range_inspect_base": {
            "manifest": base_manifest.model_dump(),
            "http_trace": base_http_trace,
        },
        "range_diff": {
            "diff": diff_report.model_dump(),
            "http_trace": diff_http_trace,
        },
        "overlap_anomaly": {
            "manifest": overlap_manifest.model_dump(),
            "http_trace": overlap_http_trace,
        },
        "header_bomb_guard": bomb_guard,
        "pickle_audit": pickle_report.model_dump(),
        "archive_tar_audit": tar_report.model_dump(),
        "archive_zip_audit": zip_report.model_dump(),
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {RESULTS_PATH}")


if __name__ == "__main__":
    main()
