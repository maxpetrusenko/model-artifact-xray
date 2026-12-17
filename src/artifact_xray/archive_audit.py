"""Zero-extraction static audit for zip, wheel, tar, and tar.gz archives."""

from __future__ import annotations

import posixpath
import re
import stat
import tarfile
import zipfile
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

MAX_COMPRESSION_RATIO = 100.0
MIN_RATIO_CHECK_BYTES = 64 * 1024
MAX_TOTAL_UNCOMPRESSED_BYTES = 512 * 1024 * 1024
MAX_SYMLINK_PAYLOAD_BYTES = 4096

_DRIVE_PREFIX_RE = re.compile(r"^[A-Za-z]:")


class ArchiveAuditError(Exception):
    """Raised when an archive cannot be opened for static inspection."""


class ArchiveFinding(BaseModel):
    """One boundary, collision, link, or ratio anomaly inside an archive."""

    code: str
    severity: Literal["error", "warning"]
    member: str
    detail: str
    target: str | None = None
    ratio: float | None = None


class ArchiveAuditReport(BaseModel):
    """Static archive inspection report produced without extracting to disk."""

    source: str
    archive_type: Literal["zip", "whl", "tar", "tar.gz"]
    member_count: int
    compressed_size: int
    total_uncompressed_size: int
    max_compression_ratio: float
    findings: list[ArchiveFinding] = Field(default_factory=list)
    clean: bool


def _is_absolute_member(raw_path: str) -> bool:
    if raw_path.startswith("/") or raw_path.startswith("\\"):
        return True
    return bool(_DRIVE_PREFIX_RE.match(raw_path))


def _has_dotdot_segment(raw_path: str) -> bool:
    parts = [p for p in raw_path.replace("\\", "/").split("/") if p]
    return ".." in parts


def _normalize_member_key(raw_path: str) -> str:
    cleaned = raw_path.replace("\\", "/")
    is_dir = cleaned.endswith("/")
    parts = [p for p in cleaned.split("/") if p not in {"", "."}]
    joined = "/".join(parts)
    if is_dir and joined:
        return f"{joined}/"
    return joined or ("/" if _is_absolute_member(raw_path) else ".")


def _check_member_path(raw_name: str, findings: list[ArchiveFinding]) -> None:
    if _is_absolute_member(raw_name):
        findings.append(
            ArchiveFinding(
                code="absolute_path",
                severity="error",
                member=raw_name,
                detail=f"Archive member uses an absolute path: {raw_name}",
            )
        )
    if _has_dotdot_segment(raw_name):
        findings.append(
            ArchiveFinding(
                code="path_traversal",
                severity="error",
                member=raw_name,
                detail=f"Archive member contains parent traversal segment '..': {raw_name}",
            )
        )


def _check_link_target(
    member_name: str,
    link_target: str,
    *,
    is_hardlink: bool,
    findings: list[ArchiveFinding],
) -> None:
    kind = "hardlink" if is_hardlink else "symlink"
    if _is_absolute_member(link_target):
        findings.append(
            ArchiveFinding(
                code="link_absolute_target",
                severity="error",
                member=member_name,
                target=link_target,
                detail=f"{kind.capitalize()} target is an absolute path: {link_target}",
            )
        )
        return

    norm_target = link_target.replace("\\", "/")
    if is_hardlink:
        resolved = posixpath.normpath(norm_target)
    else:
        member_posix = _normalize_member_key(member_name).rstrip("/")
        parent = posixpath.dirname(member_posix)
        resolved = posixpath.normpath(posixpath.join(parent, norm_target))

    if resolved == ".." or resolved.startswith("../") or _has_dotdot_segment(resolved):
        findings.append(
            ArchiveFinding(
                code=f"{kind}_escape",
                severity="error",
                member=member_name,
                target=link_target,
                detail=(
                    f"{kind.capitalize()} {member_name} -> {link_target} escapes archive root "
                    f"(resolved: {resolved})"
                ),
            )
        )


def _record_collision(
    raw_name: str,
    seen_exact: dict[str, str],
    seen_normalized: dict[str, str],
    seen_lower: dict[str, str],
    findings: list[ArchiveFinding],
) -> None:
    if raw_name in seen_exact:
        findings.append(
            ArchiveFinding(
                code="duplicate_member",
                severity="error",
                member=raw_name,
                detail=f"Exact duplicate member entry: {raw_name}",
            )
        )
        return
    seen_exact[raw_name] = raw_name

    norm_key = _normalize_member_key(raw_name)
    is_norm_duplicate = norm_key in seen_normalized
    if is_norm_duplicate:
        findings.append(
            ArchiveFinding(
                code="duplicate_member",
                severity="error",
                member=raw_name,
                detail=(
                    f"Normalized path collision with {seen_normalized[norm_key]}: {raw_name}"
                ),
            )
        )
    else:
        seen_normalized[norm_key] = raw_name

    lower_key = norm_key.lower()
    if lower_key in seen_lower:
        if not is_norm_duplicate and seen_lower[lower_key] != norm_key:
            findings.append(
                ArchiveFinding(
                    code="case_collision",
                    severity="warning",
                    member=raw_name,
                    detail=f"Case-insensitive collision with {seen_lower[lower_key]}",
                )
            )
    else:
        seen_lower[lower_key] = norm_key


def _detect_archive_type(path: Path) -> Literal["zip", "whl", "tar", "tar.gz"]:
    name_lower = path.name.lower()
    if zipfile.is_zipfile(path):
        return "whl" if name_lower.endswith(".whl") else "zip"
    if name_lower.endswith(".tar.gz") or name_lower.endswith(".tgz"):
        return "tar.gz"
    if name_lower.endswith(".tar") or tarfile.is_tarfile(path):
        return "tar"
    raise ArchiveAuditError(f"Unsupported or unrecognized archive format: {path}")


def _audit_zip(
    path: Path,
    archive_type: Literal["zip", "whl"],
    disk_size: int,
) -> ArchiveAuditReport:
    findings: list[ArchiveFinding] = []
    seen_exact: dict[str, str] = {}
    seen_normalized: dict[str, str] = {}
    seen_lower: dict[str, str] = {}

    total_uncompressed = 0
    max_ratio = 0.0
    member_count = 0

    try:
        with zipfile.ZipFile(path, "r") as zf:
            for info in zf.infolist():
                member_count += 1
                raw_name = info.filename
                _check_member_path(raw_name, findings)
                _record_collision(raw_name, seen_exact, seen_normalized, seen_lower, findings)

                unix_mode = info.external_attr >> 16
                if stat.S_ISLNK(unix_mode):
                    with zf.open(info, "r") as link_stream:
                        link_bytes = link_stream.read(MAX_SYMLINK_PAYLOAD_BYTES + 1)
                    if len(link_bytes) > MAX_SYMLINK_PAYLOAD_BYTES:
                        findings.append(
                            ArchiveFinding(
                                code="oversized_symlink",
                                severity="error",
                                member=raw_name,
                                detail="Zip symlink target exceeds 4096 bytes",
                            )
                        )
                    else:
                        link_target = link_bytes.decode("utf-8", errors="replace").strip("\x00")
                        _check_link_target(
                            raw_name, link_target, is_hardlink=False, findings=findings
                        )

                total_uncompressed += info.file_size
                if info.file_size >= MIN_RATIO_CHECK_BYTES:
                    if info.compress_size <= 0:
                        findings.append(
                            ArchiveFinding(
                                code="compression_ratio_anomaly",
                                severity="error",
                                member=raw_name,
                                ratio=float("inf"),
                                detail=(
                                    f"Member {raw_name} declares {info.file_size} uncompressed "
                                    "bytes with 0 compressed bytes"
                                ),
                            )
                        )
                        max_ratio = float("inf")
                    else:
                        ratio = info.file_size / info.compress_size
                        if ratio > max_ratio:
                            max_ratio = ratio
                        if ratio >= MAX_COMPRESSION_RATIO:
                            findings.append(
                                ArchiveFinding(
                                    code="compression_ratio_anomaly",
                                    severity="error",
                                    member=raw_name,
                                    ratio=round(ratio, 2),
                                    detail=(
                                        f"Extreme compression ratio {ratio:.1f}x "
                                        f"({info.compress_size} -> {info.file_size} bytes)"
                                    ),
                                )
                            )
    except zipfile.BadZipFile as exc:
        raise ArchiveAuditError(f"Corrupt zip archive {path}: {exc}") from exc

    if total_uncompressed > MAX_TOTAL_UNCOMPRESSED_BYTES:
        findings.append(
            ArchiveFinding(
                code="oversized_archive_uncompressed",
                severity="error",
                member="<archive>",
                detail=(
                    f"Total uncompressed size {total_uncompressed} exceeds "
                    f"{MAX_TOTAL_UNCOMPRESSED_BYTES} bytes"
                ),
            )
        )

    has_errors = any(f.severity == "error" for f in findings)
    return ArchiveAuditReport(
        source=str(path),
        archive_type=archive_type,
        member_count=member_count,
        compressed_size=disk_size,
        total_uncompressed_size=total_uncompressed,
        max_compression_ratio=round(max_ratio, 2) if max_ratio != float("inf") else 999999.0,
        findings=findings,
        clean=not has_errors,
    )


def _audit_tar(
    path: Path,
    archive_type: Literal["tar", "tar.gz"],
    disk_size: int,
) -> ArchiveAuditReport:
    findings: list[ArchiveFinding] = []
    seen_exact: dict[str, str] = {}
    seen_normalized: dict[str, str] = {}
    seen_lower: dict[str, str] = {}

    total_uncompressed = 0
    member_count = 0

    try:
        with tarfile.open(path, "r:*") as tf:
            for member in tf.getmembers():
                member_count += 1
                raw_name = member.name
                _check_member_path(raw_name, findings)
                _record_collision(raw_name, seen_exact, seen_normalized, seen_lower, findings)

                if member.issym():
                    _check_link_target(
                        raw_name, member.linkname, is_hardlink=False, findings=findings
                    )
                elif member.islnk():
                    _check_link_target(
                        raw_name, member.linkname, is_hardlink=True, findings=findings
                    )
                elif member.isdev() or member.isfifo():
                    findings.append(
                        ArchiveFinding(
                            code="special_file",
                            severity="error",
                            member=raw_name,
                            detail=f"Archive contains special device or FIFO node: {raw_name}",
                        )
                    )

                total_uncompressed += max(0, member.size)
    except (tarfile.TarError, EOFError, OSError) as exc:
        raise ArchiveAuditError(f"Corrupt tar archive {path}: {exc}") from exc

    ratio = total_uncompressed / max(disk_size, 1)
    if (
        archive_type == "tar.gz"
        and total_uncompressed >= MIN_RATIO_CHECK_BYTES
        and ratio >= MAX_COMPRESSION_RATIO
    ):
        findings.append(
            ArchiveFinding(
                code="compression_ratio_anomaly",
                severity="error",
                member="<archive>",
                ratio=round(ratio, 2),
                detail=(
                    f"Extreme tar.gz compression ratio {ratio:.1f}x "
                    f"({disk_size} -> {total_uncompressed} bytes)"
                ),
            )
        )

    if total_uncompressed > MAX_TOTAL_UNCOMPRESSED_BYTES:
        findings.append(
            ArchiveFinding(
                code="oversized_archive_uncompressed",
                severity="error",
                member="<archive>",
                detail=(
                    f"Total uncompressed size {total_uncompressed} exceeds "
                    f"{MAX_TOTAL_UNCOMPRESSED_BYTES} bytes"
                ),
            )
        )

    has_errors = any(f.severity == "error" for f in findings)
    return ArchiveAuditReport(
        source=str(path),
        archive_type=archive_type,
        member_count=member_count,
        compressed_size=disk_size,
        total_uncompressed_size=total_uncompressed,
        max_compression_ratio=round(ratio, 2),
        findings=findings,
        clean=not has_errors,
    )


def check_archive(path: str | Path) -> ArchiveAuditReport:
    """Inspect a zip, wheel, tar, or tar.gz archive without writing extracted members."""
    target = Path(path)
    if not target.exists():
        raise ArchiveAuditError(f"File not found: {target}")
    if not target.is_file():
        raise ArchiveAuditError(f"Not a regular file: {target}")

    disk_size = target.stat().st_size
    archive_type = _detect_archive_type(target)
    if archive_type in {"zip", "whl"}:
        return _audit_zip(target, archive_type, disk_size)
    return _audit_tar(target, archive_type, disk_size)
