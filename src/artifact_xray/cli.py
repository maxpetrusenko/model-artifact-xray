"""CLI entrypoint for artifact-xray."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from typing import Any

from artifact_xray.archive_audit import ArchiveAuditError, ArchiveAuditReport, check_archive
from artifact_xray.pickle_audit import PickleAuditError, PickleAuditReport, scan_pickle
from artifact_xray.safetensors import (
    ManifestDiff,
    SafetensorsError,
    SafetensorsManifest,
    diff_manifests,
    inspect_safetensors,
)


def _emit_json(payload: Any) -> None:
    print(json.dumps(payload, indent=2, sort_keys=False))


def _print_manifest(manifest: SafetensorsManifest) -> None:
    status = "VALID" if manifest.valid else "ANOMALY"
    print(f"[{status}] {manifest.source}")
    print(
        f"  source_type={manifest.source_type} "
        f"bytes_transferred={manifest.bytes_transferred} "
        f"header_size={manifest.header_size} "
        f"shard_size={manifest.shard_size}"
    )
    print(
        f"  tensors={manifest.tensor_count} "
        f"total_tensor_bytes={manifest.total_tensor_bytes}"
    )
    for name, meta in manifest.tensors.items():
        print(
            f"  - {name} dtype={meta.dtype} shape={meta.shape} "
            f"offsets={list(meta.data_offsets)} bytes={meta.byte_length}"
        )
    if manifest.issues:
        print("  issues:")
        for issue in manifest.issues:
            print(f"    [{issue.severity}] {issue.code} ({issue.tensor or '-'}): {issue.detail}")


def _print_diff(diff: ManifestDiff) -> None:
    print(f"[DIFF] {diff.base_source} -> {diff.target_source}")
    print(
        f"  bytes_transferred={diff.bytes_transferred} "
        f"(base={diff.base_bytes_transferred}, target={diff.target_bytes_transferred})"
    )
    print(
        f"  identical={len(diff.identical)} "
        f"modified={len(diff.modified)} "
        f"added={len(diff.added)} "
        f"removed={len(diff.removed)} "
        f"offset_shifted={len(diff.offset_shifted)}"
    )
    for mod in diff.modified:
        print(
            f"  * modified {mod.name} "
            f"shape {mod.old_shape}->{mod.new_shape} "
            f"dtype {mod.old_dtype}->{mod.new_dtype} "
            f"byte_delta={mod.byte_delta:+d}"
        )
    for name, meta in diff.added.items():
        print(f"  + added {name} dtype={meta.dtype} shape={meta.shape} bytes={meta.byte_length}")
    for name, meta in diff.removed.items():
        print(f"  - removed {name} dtype={meta.dtype} shape={meta.shape} bytes={meta.byte_length}")


def _print_pickle(report: PickleAuditReport) -> None:
    status = "CLEAN" if report.clean else "FLAGGED"
    print(f"[{status}] {report.source} ({report.container_type})")
    print(
        f"  streams={len(report.streams_scanned)} "
        f"opcodes={report.total_opcodes} "
        f"callable_ops={report.callable_op_count} "
        f"flagged={report.flagged_count}"
    )
    for finding in report.findings:
        print(
            f"  - [{finding.category}] {finding.stream}@{finding.position} "
            f"{finding.opcode} {finding.symbol}"
        )


def _print_archive(report: ArchiveAuditReport) -> None:
    status = "CLEAN" if report.clean else "ANOMALY"
    print(f"[{status}] {report.source} ({report.archive_type})")
    print(
        f"  members={report.member_count} "
        f"compressed={report.compressed_size} "
        f"uncompressed={report.total_uncompressed_size} "
        f"max_ratio={report.max_compression_ratio}x"
    )
    for finding in report.findings:
        print(f"  - [{finding.severity}] {finding.code} {finding.member} ({finding.detail})")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="artifact-xray",
        description="Zero-execution static inspector for safetensors, pickles, and ML archives.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_inspect = sub.add_parser("inspect", help="Inspect a local or HTTP safetensors manifest.")
    p_inspect.add_argument("target", help="Local path or HTTP/HTTPS URL to a .safetensors shard.")
    p_inspect.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")

    p_diff = sub.add_parser("diff", help="Diff two safetensors manifests without tensor bodies.")
    p_diff.add_argument("base", help="Base .safetensors path or HTTP/HTTPS URL.")
    p_diff.add_argument("target", help="Target .safetensors path or HTTP/HTTPS URL.")
    p_diff.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")

    p_pickle = sub.add_parser(
        "pickle-scan",
        help="Statically audit pickle opcodes in .pkl or PyTorch zip containers.",
    )
    p_pickle.add_argument("path", help="Path to .pkl, .bin, .pt, or .pth artifact.")
    p_pickle.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")

    p_archive = sub.add_parser(
        "archive-check",
        help="Check zip, wheel, tar, or tar.gz members without extracting to disk.",
    )
    p_archive.add_argument("path", help="Path to archive file.")
    p_archive.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        if args.command == "inspect":
            manifest = inspect_safetensors(args.target)
            if args.as_json:
                _emit_json(manifest.model_dump())
            else:
                _print_manifest(manifest)
            return 0 if manifest.valid else 1

        if args.command == "diff":
            diff = diff_manifests(args.base, args.target)
            if args.as_json:
                _emit_json(diff.model_dump())
            else:
                _print_diff(diff)
            return 0 if (diff.base_valid and diff.target_valid) else 1

        if args.command == "pickle-scan":
            report = scan_pickle(args.path)
            if args.as_json:
                _emit_json(report.model_dump())
            else:
                _print_pickle(report)
            return 0 if report.clean else 1

        if args.command == "archive-check":
            report = check_archive(args.path)
            if args.as_json:
                _emit_json(report.model_dump())
            else:
                _print_archive(report)
            return 0 if report.clean else 1

    except SafetensorsError as exc:
        if args.as_json:
            _emit_json({"error": str(exc), "code": exc.code})
        else:
            print(f"error [{exc.code}]: {exc}", file=sys.stderr)
        return 2
    except (PickleAuditError, ArchiveAuditError) as exc:
        if args.as_json:
            _emit_json({"error": str(exc), "code": "audit_error"})
        else:
            print(f"error: {exc}", file=sys.stderr)
        return 2

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
