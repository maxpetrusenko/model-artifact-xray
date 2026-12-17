"""Tests for static pickle bytecode inspection without code execution."""

from __future__ import annotations

import ast
import inspect
import struct
import zipfile
from pathlib import Path

from artifact_xray import pickle_audit
from artifact_xray.pickle_audit import scan_pickle


def _p4_stack_global(module: str, name: str) -> bytes:
    """Assemble minimal valid protocol-4 stream referencing module.name via STACK_GLOBAL."""
    mod_b = module.encode("utf-8")
    name_b = name.encode("utf-8")
    return (
        b"\x80\x04"
        + b"\x8c"
        + struct.pack("B", len(mod_b))
        + mod_b
        + b"\x8c"
        + struct.pack("B", len(name_b))
        + name_b
        + b"\x93"  # STACK_GLOBAL
        + b"\x29"  # EMPTY_TUPLE
        + b"\x52"  # REDUCE
        + b"."     # STOP
    )


def test_pickle_audit_never_imports_unsafe_deserializers() -> None:
    source = inspect.getsource(pickle_audit)
    tree = ast.parse(source)
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])

    assert "pickletools" in imported
    assert imported.isdisjoint({"pickle", "_pickle", "cPickle", "marshal", "shelve"})


def test_clean_raw_pickle_stream(tmp_path: Path) -> None:
    # Protocol 4 dict {"layer": 1}
    clean_bytes = b"\x80\x04\x7d\x8c\x05layer\x4b\x01\x73."
    pkl_path = tmp_path / "clean.pkl"
    pkl_path.write_bytes(clean_bytes)

    report = scan_pickle(pkl_path)
    assert report.container_type == "raw-pickle"
    assert report.clean is True
    assert report.flagged_count == 0
    assert report.category_counts == {
        "code-execution": 0,
        "io-network": 0,
        "dynamic-eval": 0,
    }


def test_flags_all_three_parent_categories(tmp_path: Path) -> None:
    p_exec = tmp_path / "exec_global.pkl"
    p_exec.write_bytes(b"cos\nsystem\n(S'echo ok'\ntR.")

    r_exec = scan_pickle(p_exec)
    assert r_exec.clean is False
    assert r_exec.category_counts["code-execution"] == 1
    assert r_exec.findings[0].symbol == "os.system"

    p_net = tmp_path / "net_stack_global.pkl"
    p_net.write_bytes(_p4_stack_global("socket", "socket"))

    r_net = scan_pickle(p_net)
    assert r_net.clean is False
    assert r_net.category_counts["io-network"] == 1
    assert r_net.findings[0].symbol == "socket.socket"

    p_eval = tmp_path / "eval_stack_global.pkl"
    p_eval.write_bytes(_p4_stack_global("builtins", "eval"))

    r_eval = scan_pickle(p_eval)
    assert r_eval.clean is False
    assert r_eval.category_counts["dynamic-eval"] == 1
    assert r_eval.findings[0].symbol == "builtins.eval"


def test_memo_indirected_stack_global_and_unresolved(tmp_path: Path) -> None:
    # Push "builtins", MEMOIZE(0), POP, push "exec", MEMOIZE(1), POP, BINGET 0/1, STACK_GLOBAL
    memo_stream = (
        b"\x80\x04"
        b"\x8c\x08builtins\x940"
        b"\x8c\x04exec\x940"
        b"h\x00h\x01\x93."
    )
    memo_path = tmp_path / "memo_exec.pkl"
    memo_path.write_bytes(memo_stream)
    report = scan_pickle(memo_path)
    assert report.clean is False
    assert report.category_counts["dynamic-eval"] == 1
    assert report.findings[0].symbol == "builtins.exec"

    # Non-string STACK_GLOBAL cannot resolve statically -> flagged dynamic-eval
    unresolved_stream = b"\x80\x04K\x01K\x02\x93."
    unres_path = tmp_path / "unresolved.pkl"
    unres_path.write_bytes(unresolved_stream)
    unres_report = scan_pickle(unres_path)
    assert unres_report.clean is False
    assert unres_report.findings[0].code == "unresolved_stack_global"
    assert unres_report.findings[0].category == "dynamic-eval"


def test_pytorch_zip_container_clean_and_flagged(tmp_path: Path) -> None:
    clean_pt = tmp_path / "clean_weights.pt"
    clean_pkl = (
        b"\x80\x04"
        b"\x8c\x0bcollections\x8c\x0bOrderedDict\x93\x29\x52"
        b"\x8c\x05torch\x8c\x0cFloatStorage\x93."
    )
    with zipfile.ZipFile(clean_pt, "w") as zf:
        zf.writestr("archive/version", "3\n")
        zf.writestr("archive/data.pkl", clean_pkl)
        zf.writestr("archive/data/0", b"\x00" * 64)

    clean_rep = scan_pickle(clean_pt)
    assert clean_rep.container_type == "pytorch-zip"
    assert clean_rep.streams_scanned == ["archive/data.pkl"]
    assert clean_rep.clean is True
    assert not (tmp_path / "archive").exists()

    bad_pt = tmp_path / "flagged_weights.pt"
    with zipfile.ZipFile(bad_pt, "w") as zf:
        zf.writestr("archive/data.pkl", _p4_stack_global("subprocess", "Popen"))
        zf.writestr("archive/data/0", b"\x00" * 16)

    bad_rep = scan_pickle(bad_pt)
    assert bad_rep.container_type == "pytorch-zip"
    assert bad_rep.clean is False
    assert bad_rep.category_counts["code-execution"] == 1
    assert bad_rep.findings[0].symbol == "subprocess.Popen"
    assert not (tmp_path / "archive").exists()
