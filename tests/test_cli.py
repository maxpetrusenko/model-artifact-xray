"""End-to-end CLI tests across all 4 artifact-xray subcommands."""

from __future__ import annotations

import json
import struct
import zipfile
from pathlib import Path

from artifact_xray.cli import main as cli_main


def _make_safetensors(path: Path, header: dict) -> None:
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    max_end = max(v["data_offsets"][1] for v in header.values())
    path.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + b"\x00" * max_end)


def test_cli_all_subcommands_json(tmp_path: Path, capsys) -> None:
    base = tmp_path / "a.safetensors"
    target = tmp_path / "b.safetensors"
    _make_safetensors(base, {"w": {"dtype": "F16", "shape": [2, 4], "data_offsets": [0, 16]}})
    _make_safetensors(
        target,
        {
            "w": {"dtype": "F16", "shape": [2, 8], "data_offsets": [0, 32]},
            "b": {"dtype": "F16", "shape": [8], "data_offsets": [32, 48]},
        },
    )

    assert cli_main(["inspect", str(base), "--json"]) == 0
    inspect_out = json.loads(capsys.readouterr().out)
    assert inspect_out["valid"] is True
    assert inspect_out["tensor_count"] == 1

    assert cli_main(["diff", str(base), str(target), "--json"]) == 0
    diff_out = json.loads(capsys.readouterr().out)
    assert diff_out["modified"][0]["name"] == "w"
    assert "b" in diff_out["added"]

    bad_pkl = tmp_path / "bad.pkl"
    bad_pkl.write_bytes(b"\x80\x04\x8c\x08builtins\x8c\x04eval\x93.")
    assert cli_main(["pickle-scan", str(bad_pkl), "--json"]) == 1
    pkl_out = json.loads(capsys.readouterr().out)
    assert pkl_out["clean"] is False
    assert pkl_out["category_counts"]["dynamic-eval"] == 1

    bad_zip = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../escape.txt", "x")
    assert cli_main(["archive-check", str(bad_zip), "--json"]) == 1
    arc_out = json.loads(capsys.readouterr().out)
    assert arc_out["clean"] is False
    assert arc_out["findings"][0]["code"] == "path_traversal"


def test_cli_text_output_and_missing_file(tmp_path: Path, capsys) -> None:
    base = tmp_path / "ok.safetensors"
    _make_safetensors(base, {"w": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}})

    assert cli_main(["inspect", str(base)]) == 0
    text_out = capsys.readouterr().out
    assert "[VALID]" in text_out

    assert cli_main(["inspect", str(tmp_path / "missing.safetensors"), "--json"]) == 2
    err_json = json.loads(capsys.readouterr().out)
    assert err_json["code"] == "invalid_safetensors"
