# Forum launch drafts (held unposted)

## Show HN

### Title

`Show HN: artifact-xray - Inspect safetensors over HTTP Range, pickle opcodes, and archives without execution`

### Body

I built a small CLI (`model-artifact-xray` / `artifact-xray`) for checking ML model files before downloading gigabytes of tensors or calling loaders.

Three parts under the hood:

1. `.safetensors` inspection and diffing over HTTP `Range` (`bytes=0-7`, then `bytes=8..8+hdr_len-1`). On a 2 MiB synthetic shard in tests, inspecting the manifest transferred 321 bytes and diffing two shards transferred 736 bytes across 4 requests. Headers declaring more than 16 MiB abort immediately after the initial 8-byte read. It also flags negative, out-of-bounds, shape-mismatched, and overlapping `data_offsets`.
2. Static pickle scanning via stdlib `pickletools.genops` only (`pickle` and `marshal` are never imported). It reads raw `.pkl` streams and `*/data.pkl` members inside PyTorch zip files in memory, tracks symbolic `MEMOIZE`/`BINGET` stack strings for `STACK_GLOBAL`, and groups hits into `code-execution`, `io-network`, and `dynamic-eval`.
3. Zero-extraction archive checks for `.zip`, `.whl`, `.tar`, and `.tar.gz`/`.tgz` catching `..` traversal, absolute paths, symlink/hardlink escapes, normalized duplicate member collisions, and >=100x compression ratio anomalies.

Runtime dependency is just `pydantic>=2.7` on Python >=3.11. Feedback on missing opcode edge cases or HTTP server quirks where `Range` behaves strangely is welcome.

## r/LocalLLaMA

### Title

`Built a zero-download safetensors HTTP Range diff + static pickle/archive scanner (artifact-xray)`

### Body

Got tired of pulling full model shards just to see which layer shapes changed between revisions or whether a random `.pt`/`.tar` drop has suspicious opcodes or path traversal entries.

`artifact-xray` splits checks into four subcommands:

- `artifact-xray inspect <file-or-url>` reads only bytes `0-7` and the JSON manifest via HTTP `Range` (321 bytes on a 2.1 MiB test shard), rejects headers over 16 MiB at byte 8, and catches overlapping `data_offsets` or dtype/shape byte mismatches.
- `artifact-xray diff <base> <target>` compares two local or remote safetensors headers without touching weight payloads (736 bytes transferred across two ~2 MiB test shards to detect a changed projection slice, an added row, and downstream offset shifts).
- `artifact-xray pickle-scan <path>` walks `.pkl` or PyTorch zip `data.pkl` streams with `pickletools.genops` only (never calls `pickle.loads`), flagging `code-execution`, `io-network`, and `dynamic-eval` globals including `STACK_GLOBAL` + `MEMOIZE`/`BINGET` pairs.
- `artifact-xray archive-check <path>` checks zip, wheel, tar, and tar.gz members in memory for `..` traversal, symlink/hardlink escapes, duplicate names, and decompression ratio bombs without writing extracted files to disk.

Everything runs offline or against local HTTP servers with `uv run pytest -v` and emits `--json` for CI gates.

## r/netsec

### Title

`Zero-execution static inspector for safetensors HTTP Range headers, pickle opcodes, and ML archive boundaries`

### Body

Sharing `model-artifact-xray`, a MIT-licensed Python CLI for triage on untrusted ML artifacts (`safetensors`, `.pkl`/`.pt`, `.zip`/`.whl`/`.tar.gz`) without executing deserializers or extracting archives to disk.

Implementation notes for review:

- Header DoS guard reads `Range: bytes=0-7` first (`Accept-Encoding: identity`), unpacks the little-endian `uint64` header size, and aborts before issuing the second request if declared size exceeds `MAX_HEADER_BYTES` (16 MiB) or exceeds shard length.
- Safetensors slice validation sorts tensor intervals and rejects negative offsets, `begin > end`, `byte_length != prod(shape) * dtype_size`, out-of-bounds slices, and overlapping tensor regions (`curr.begin < prev.end`).
- Pickle auditing relies strictly on `pickletools.genops` with an AST unit test verifying `pickle`, `_pickle`, `cPickle`, `marshal`, and `shelve` are absent from imports. A symbolic stack/memo tracker resolves `STACK_GLOBAL` pairs pushed through `MEMOIZE`/`BINGET` and flags unresolvable dynamic globals.
- Archive auditing inspects tar `SYMTYPE`/`LNKTYPE` targets and zip `S_ISLNK` mode targets (bounded 4 KiB read in memory), mixed-separator `..` traversal, normalized member collisions (`./file` vs `file`), and compression ratios >=100x on members >=64 KiB.

Treat a clean `pickle-scan` as one static gate rather than full sandboxing against unknown C-extension deserializers. Bug reports on parser edge cases are welcome in `SECURITY.md`.
