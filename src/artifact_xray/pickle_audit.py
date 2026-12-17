"""Static pickle bytecode scanner backed strictly by stdlib pickletools."""

from __future__ import annotations

import io
import pickletools
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

MAX_PICKLE_BYTES = 64 * 1024 * 1024

RiskCategory = Literal["code-execution", "io-network", "dynamic-eval"]


class PickleAuditError(Exception):
    """Raised when a pickle artifact cannot be read statically."""


class PickleGlobalRef(BaseModel):
    """Global symbol reference discovered in a pickle opcode stream."""

    stream: str
    opcode: str
    position: int
    module: str
    name: str
    category: RiskCategory | None = None


class PickleFinding(BaseModel):
    """Suspicious global reference or opcode detected statically."""

    stream: str
    category: RiskCategory
    severity: Literal["high", "medium"]
    code: str
    opcode: str
    position: int
    symbol: str
    detail: str


class PickleAuditReport(BaseModel):
    """Static audit report for raw pickle files or PyTorch zip containers."""

    source: str
    container_type: Literal["raw-pickle", "pytorch-zip"]
    streams_scanned: list[str] = Field(default_factory=list)
    total_opcodes: int
    callable_op_count: int
    globals_referenced: list[PickleGlobalRef] = Field(default_factory=list)
    findings: list[PickleFinding] = Field(default_factory=list)
    category_counts: dict[str, int] = Field(default_factory=dict)
    flagged_count: int
    clean: bool


_CODE_EXECUTION_MODULES: frozenset[str] = frozenset(
    {
        "os",
        "posix",
        "nt",
        "subprocess",
        "pty",
        "commands",
        "popen2",
        "ctypes",
        "cffi",
        "shutil",
        "multiprocessing",
        "threading",
        "concurrent",
        "pip",
        "ensurepip",
        "webbrowser",
        "distutils",
        "setuptools",
        "pkg_resources",
        "venv",
    }
)

_CODE_EXECUTION_SYMBOLS: frozenset[tuple[str, str]] = frozenset(
    {
        ("asyncio", "create_subprocess_exec"),
        ("asyncio", "create_subprocess_shell"),
        ("asyncio.subprocess", "create_subprocess_exec"),
        ("asyncio.subprocess", "create_subprocess_shell"),
        ("platform", "popen"),
        ("sys", "exit"),
        ("sys", "settrace"),
        ("sys", "setprofile"),
        ("torch.hub", "load"),
        ("torch.hub", "load_state_dict_from_url"),
    }
)

_IO_NETWORK_MODULES: frozenset[str] = frozenset(
    {
        "socket",
        "socketserver",
        "http",
        "urllib",
        "urllib2",
        "urllib3",
        "requests",
        "httpx",
        "aiohttp",
        "ftplib",
        "smtplib",
        "poplib",
        "imaplib",
        "telnetlib",
        "ssl",
        "xmlrpc",
        "BaseHTTPServer",
        "SimpleHTTPServer",
        "CGIHTTPServer",
        "pathlib",
        "io",
        "_io",
        "tempfile",
        "sqlite3",
        "glob",
        "fileinput",
        "mmap",
    }
)

_IO_NETWORK_SYMBOLS: frozenset[tuple[str, str]] = frozenset(
    {
        ("builtins", "open"),
        ("__builtin__", "open"),
    }
)

_DYNAMIC_EVAL_MODULES: frozenset[str] = frozenset(
    {
        "importlib",
        "runpy",
        "code",
        "codeop",
        "marshal",
        "pickle",
        "_pickle",
        "cPickle",
        "dill",
        "cloudpickle",
        "joblib",
        "linecache",
        "inspect",
        "ast",
        "dis",
    }
)

_DYNAMIC_EVAL_SYMBOLS: frozenset[tuple[str, str]] = frozenset(
    {
        ("builtins", "eval"),
        ("builtins", "exec"),
        ("builtins", "compile"),
        ("builtins", "__import__"),
        ("builtins", "getattr"),
        ("builtins", "setattr"),
        ("builtins", "delattr"),
        ("builtins", "globals"),
        ("builtins", "locals"),
        ("builtins", "vars"),
        ("builtins", "breakpoint"),
        ("__builtin__", "eval"),
        ("__builtin__", "exec"),
        ("__builtin__", "compile"),
        ("__builtin__", "__import__"),
        ("__builtin__", "getattr"),
        ("__builtin__", "setattr"),
        ("types", "FunctionType"),
        ("types", "CodeType"),
        ("types", "ModuleType"),
        ("operator", "methodcaller"),
        ("operator", "attrgetter"),
        ("codecs", "decode"),
        ("functools", "partial"),
    }
)

_CALLABLE_OPCODES: frozenset[str] = frozenset(
    {"REDUCE", "BUILD", "INST", "OBJ", "NEWOBJ", "NEWOBJ_EX"}
)
_EXTENSION_OPCODES: frozenset[str] = frozenset({"EXT1", "EXT2", "EXT4"})
_STRING_PUSH_OPCODES: frozenset[str] = frozenset(
    {
        "STRING",
        "BINSTRING",
        "SHORT_BINSTRING",
        "UNICODE",
        "BINUNICODE",
        "SHORT_BINUNICODE",
        "BINUNICODE8",
    }
)

_MARK = object()
_UNKNOWN = object()


def _root_module(module: str) -> str:
    return module.split(".", 1)[0]


def _classify_symbol(module: str, name: str) -> tuple[RiskCategory, str] | None:
    root = _root_module(module)

    if (module, name) in _CODE_EXECUTION_SYMBOLS or root in _CODE_EXECUTION_MODULES:
        return (
            "code-execution",
            f"Global {module}.{name} can execute processes or native calls",
        )

    if (module, name) in _IO_NETWORK_SYMBOLS or root in _IO_NETWORK_MODULES:
        return (
            "io-network",
            f"Global {module}.{name} exposes filesystem or network I/O",
        )

    if (module, name) in _DYNAMIC_EVAL_SYMBOLS or root in _DYNAMIC_EVAL_MODULES:
        return (
            "dynamic-eval",
            f"Global {module}.{name} supports dynamic code loading or evaluation",
        )

    return None


def _pop_to_mark(stack: list[Any]) -> list[Any]:
    items: list[Any] = []
    while stack:
        top = stack.pop()
        if top is _MARK:
            break
        items.append(top)
    items.reverse()
    return items


def _scan_pickle_stream(
    data: bytes,
    stream_name: str,
) -> tuple[int, int, list[PickleGlobalRef], list[PickleFinding]]:
    total_opcodes = 0
    callable_ops = 0
    globals_found: list[PickleGlobalRef] = []
    findings: list[PickleFinding] = []

    stack: list[Any] = []
    memo: dict[int, Any] = {}
    memo_next = 0

    try:
        ops = pickletools.genops(io.BytesIO(data))
        for op, arg, pos in ops:
            total_opcodes += 1
            opname = op.name

            if opname in _CALLABLE_OPCODES:
                callable_ops += 1

            if opname in _STRING_PUSH_OPCODES:
                stack.append(arg if isinstance(arg, str) else _UNKNOWN)
                continue

            if opname in {
                "INT",
                "BININT",
                "BININT1",
                "BININT2",
                "LONG",
                "LONG1",
                "LONG4",
                "FLOAT",
                "BINFLOAT",
                "NONE",
                "NEWTRUE",
                "NEWFALSE",
                "BYTES",
                "BINBYTES",
                "SHORT_BINBYTES",
                "BINBYTES8",
                "BYTEARRAY8",
                "EMPTY_LIST",
                "EMPTY_DICT",
                "EMPTY_TUPLE",
                "EMPTY_SET",
            }:
                stack.append(arg if opname in {"INT", "BININT", "BININT1", "BININT2"} else _UNKNOWN)
                continue

            if opname == "MARK":
                stack.append(_MARK)
                continue

            if opname == "POP":
                if stack:
                    stack.pop()
                continue

            if opname == "POP_MARK":
                _pop_to_mark(stack)
                continue

            if opname == "DUP":
                if stack:
                    stack.append(stack[-1])
                continue

            if opname in {"PUT", "BINPUT", "LONG_BINPUT"}:
                if stack and isinstance(arg, int):
                    memo[arg] = stack[-1]
                continue

            if opname == "MEMOIZE":
                if stack:
                    memo[memo_next] = stack[-1]
                    memo_next += 1
                continue

            if opname in {"GET", "BINGET", "LONG_BINGET"}:
                if isinstance(arg, int):
                    stack.append(memo.get(arg, _UNKNOWN))
                else:
                    stack.append(_UNKNOWN)
                continue

            if opname in {"TUPLE", "LIST", "DICT", "SET", "FROZENSET"}:
                _pop_to_mark(stack)
                stack.append(_UNKNOWN)
                continue

            if opname == "TUPLE1":
                if stack:
                    stack.pop()
                stack.append(_UNKNOWN)
                continue

            if opname == "TUPLE2":
                for _ in range(2):
                    if stack:
                        stack.pop()
                stack.append(_UNKNOWN)
                continue

            if opname == "TUPLE3":
                for _ in range(3):
                    if stack:
                        stack.pop()
                stack.append(_UNKNOWN)
                continue

            if opname in {"APPEND", "SETITEM", "BUILD"}:
                if len(stack) >= 2:
                    stack.pop()
                continue

            if opname in {"APPENDS", "SETITEMS", "ADDITEMS"}:
                _pop_to_mark(stack)
                continue

            if opname in {"REDUCE", "NEWOBJ"}:
                if stack:
                    stack.pop()
                continue

            if opname == "NEWOBJ_EX":
                for _ in range(2):
                    if stack:
                        stack.pop()
                continue

            if opname in {"GLOBAL", "INST"}:
                raw_sym = str(arg or "")
                module, _, attr = raw_sym.partition(" ")
                if not attr and "\n" in raw_sym:
                    module, _, attr = raw_sym.partition("\n")
                classification = _classify_symbol(module, attr)
                category = classification[0] if classification else None
                globals_found.append(
                    PickleGlobalRef(
                        stream=stream_name,
                        opcode=opname,
                        position=pos,
                        module=module,
                        name=attr,
                        category=category,
                    )
                )
                if classification:
                    cat, detail = classification
                    findings.append(
                        PickleFinding(
                            stream=stream_name,
                            category=cat,
                            severity="high",
                            code="flagged_global",
                            opcode=opname,
                            position=pos,
                            symbol=f"{module}.{attr}" if attr else module,
                            detail=detail,
                        )
                    )
                if opname == "INST":
                    _pop_to_mark(stack)
                stack.append(_UNKNOWN)
                continue

            if opname == "STACK_GLOBAL":
                attr_val = stack.pop() if stack else _UNKNOWN
                mod_val = stack.pop() if stack else _UNKNOWN
                if isinstance(mod_val, str) and isinstance(attr_val, str):
                    classification = _classify_symbol(mod_val, attr_val)
                    category = classification[0] if classification else None
                    globals_found.append(
                        PickleGlobalRef(
                            stream=stream_name,
                            opcode=opname,
                            position=pos,
                            module=mod_val,
                            name=attr_val,
                            category=category,
                        )
                    )
                    if classification:
                        cat, detail = classification
                        findings.append(
                            PickleFinding(
                                stream=stream_name,
                                category=cat,
                                severity="high",
                                code="flagged_global",
                                opcode=opname,
                                position=pos,
                                symbol=f"{mod_val}.{attr_val}",
                                detail=detail,
                            )
                        )
                else:
                    findings.append(
                        PickleFinding(
                            stream=stream_name,
                            category="dynamic-eval",
                            severity="medium",
                            code="unresolved_stack_global",
                            opcode=opname,
                            position=pos,
                            symbol="<dynamic>",
                            detail=(
                                "STACK_GLOBAL module or attribute could not be statically resolved"
                            ),
                        )
                    )
                stack.append(_UNKNOWN)
                continue

            if opname in _EXTENSION_OPCODES:
                findings.append(
                    PickleFinding(
                        stream=stream_name,
                        category="code-execution",
                        severity="medium",
                        code="extension_opcode",
                        opcode=opname,
                        position=pos,
                        symbol=f"copyreg.ext:{arg}",
                        detail=f"Pickle extension registry opcode {opname} resolves opaque types",
                    )
                )
                stack.append(_UNKNOWN)
                continue

            if opname == "BINPERSID":
                if stack:
                    stack.pop()
                stack.append(_UNKNOWN)
            elif opname == "PERSID":
                stack.append(_UNKNOWN)
            elif opname == "OBJ":
                _pop_to_mark(stack)
                stack.append(_UNKNOWN)
    except (ValueError, StopIteration, EOFError) as exc:
        findings.append(
            PickleFinding(
                stream=stream_name,
                category="dynamic-eval",
                severity="medium",
                code="malformed_pickle_stream",
                opcode="ERROR",
                position=max(0, total_opcodes),
                symbol="<stream>",
                detail=f"Static opcode decoding terminated early: {exc}",
            )
        )

    return total_opcodes, callable_ops, globals_found, findings


def scan_pickle(
    path: str | Path,
    *,
    max_pickle_bytes: int = MAX_PICKLE_BYTES,
) -> PickleAuditReport:
    """Scan a raw pickle stream or PyTorch zip container without loading or executing code."""
    target = Path(path)
    if not target.exists():
        raise PickleAuditError(f"File not found: {target}")
    if not target.is_file():
        raise PickleAuditError(f"Not a regular file: {target}")

    streams_scanned: list[str] = []
    total_opcodes = 0
    callable_op_count = 0
    all_globals: list[PickleGlobalRef] = []
    all_findings: list[PickleFinding] = []

    if zipfile.is_zipfile(target):
        container_type: Literal["raw-pickle", "pytorch-zip"] = "pytorch-zip"
        try:
            with zipfile.ZipFile(target, "r") as zf:
                pkl_members = [
                    info for info in zf.infolist() if info.filename.lower().endswith(".pkl")
                ]
                if not pkl_members:
                    raise PickleAuditError(
                        f"Zip container {target} contains no .pkl streams"
                    )
                for info in pkl_members:
                    if info.file_size > max_pickle_bytes:
                        raise PickleAuditError(
                            f"Zip pickle stream {info.filename} exceeds {max_pickle_bytes} bytes"
                        )
                    with zf.open(info, "r") as member_stream:
                        payload = member_stream.read(max_pickle_bytes + 1)
                    if len(payload) > max_pickle_bytes:
                        raise PickleAuditError(
                            f"Zip pickle stream {info.filename} exceeds {max_pickle_bytes} bytes"
                        )
                    streams_scanned.append(info.filename)
                    ops, calls, globs, finds = _scan_pickle_stream(payload, info.filename)
                    total_opcodes += ops
                    callable_op_count += calls
                    all_globals.extend(globs)
                    all_findings.extend(finds)
        except zipfile.BadZipFile as exc:
            raise PickleAuditError(f"Corrupt zip container {target}: {exc}") from exc
    else:
        container_type = "raw-pickle"
        file_size = target.stat().st_size
        if file_size > max_pickle_bytes:
            raise PickleAuditError(
                f"Pickle file {target} ({file_size} bytes) exceeds {max_pickle_bytes} bytes"
            )
        payload = target.read_bytes()
        streams_scanned.append(target.name)
        ops, calls, globs, finds = _scan_pickle_stream(payload, target.name)
        total_opcodes += ops
        callable_op_count += calls
        all_globals.extend(globs)
        all_findings.extend(finds)

    counts = Counter(f.category for f in all_findings)
    category_counts = {
        "code-execution": counts.get("code-execution", 0),
        "io-network": counts.get("io-network", 0),
        "dynamic-eval": counts.get("dynamic-eval", 0),
    }

    return PickleAuditReport(
        source=str(target),
        container_type=container_type,
        streams_scanned=streams_scanned,
        total_opcodes=total_opcodes,
        callable_op_count=callable_op_count,
        globals_referenced=all_globals,
        findings=all_findings,
        category_counts=category_counts,
        flagged_count=len(all_findings),
        clean=len(all_findings) == 0,
    )
