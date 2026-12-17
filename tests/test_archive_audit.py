"""Tests for static archive boundary auditing without extracting to disk."""

from __future__ import annotations

import io
import stat
import tarfile
import zipfile
from pathlib import Path

import pytest

from artifact_xray.archive_audit import check_archive


def test_clean_zip_and_tar_gz(tmp_path: Path) -> None:
    clean_zip = tmp_path / "clean.whl"
    with zipfile.ZipFile(clean_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("pkg/__init__.py", "VERSION = '0.1.0'\n")
        zf.writestr("pkg/model.json", '{"layers": 2}\n')

    rep_zip = check_archive(clean_zip)
    assert rep_zip.archive_type == "whl"
    assert rep_zip.clean is True
    assert rep_zip.member_count == 2

    clean_tgz = tmp_path / "clean.tar.gz"
    with tarfile.open(clean_tgz, "w:gz") as tf:
        data = b"model config\n"
        info = tarfile.TarInfo("bundle/config.yaml")
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))

    rep_tgz = check_archive(clean_tgz)
    assert rep_tgz.archive_type == "tar.gz"
    assert rep_tgz.clean is True
    assert rep_tgz.member_count == 1


@pytest.mark.filterwarnings("ignore:Duplicate name")
def test_zip_traversal_duplicate_symlink_and_ratio_bomb(tmp_path: Path) -> None:
    evil_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("../../outside.txt", "escape")
        zf.writestr("/etc/cron.d/job", "abs")
        zf.writestr("pkg/mod.py", "a = 1\n")
        zf.writestr("pkg/mod.py", "a = 2\n")

        sym_info = zipfile.ZipInfo("pkg/link")
        sym_info.create_system = 3
        sym_info.external_attr = (stat.S_IFLNK | 0o777) << 16
        zf.writestr(sym_info, "../../secret.key")

        zf.writestr("bomb.bin", b"\x00" * (1024 * 1024))

    report = check_archive(evil_zip)
    assert report.clean is False
    codes = {f.code for f in report.findings}
    assert "path_traversal" in codes
    assert "absolute_path" in codes
    assert "duplicate_member" in codes
    assert "symlink_escape" in codes
    assert "compression_ratio_anomaly" in codes
    assert not (tmp_path / "pkg").exists()
    assert not (tmp_path / "bomb.bin").exists()


def test_tar_traversal_links_and_compression_bomb(tmp_path: Path) -> None:
    evil_tar = tmp_path / "evil.tar"
    with tarfile.open(evil_tar, "w") as tf:
        payload = b"x"
        t_trav = tarfile.TarInfo("../escape.sh")
        t_trav.size = len(payload)
        tf.addfile(t_trav, io.BytesIO(payload))

        t_sym = tarfile.TarInfo("sub/symlink_out")
        t_sym.type = tarfile.SYMTYPE
        t_sym.linkname = "../../etc/passwd"
        tf.addfile(t_sym)

        t_hard = tarfile.TarInfo("hard_out")
        t_hard.type = tarfile.LNKTYPE
        t_hard.linkname = "/etc/shadow"
        tf.addfile(t_hard)

        t_dup1 = tarfile.TarInfo("weights.json")
        t_dup1.size = 2
        tf.addfile(t_dup1, io.BytesIO(b"{}"))

        t_dup2 = tarfile.TarInfo("./weights.json")
        t_dup2.size = 2
        tf.addfile(t_dup2, io.BytesIO(b"{}"))

    tar_rep = check_archive(evil_tar)
    assert tar_rep.clean is False
    tar_codes = {f.code for f in tar_rep.findings}
    assert "path_traversal" in tar_codes
    assert "symlink_escape" in tar_codes
    assert "link_absolute_target" in tar_codes
    assert "duplicate_member" in tar_codes
    assert not (tmp_path / "sub").exists()

    bomb_tgz = tmp_path / "bomb.tgz"
    with tarfile.open(bomb_tgz, "w:gz") as tf:
        zeros = b"\x00" * (1024 * 1024)
        info = tarfile.TarInfo("zeros.bin")
        info.size = len(zeros)
        tf.addfile(info, io.BytesIO(zeros))

    bomb_rep = check_archive(bomb_tgz)
    assert bomb_rep.clean is False
    assert any(f.code == "compression_ratio_anomaly" for f in bomb_rep.findings)
    assert not (tmp_path / "zeros.bin").exists()
