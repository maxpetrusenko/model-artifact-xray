# Auditing ML model drops without downloading weights or running deserializers

![Cross-section blueprint of a model shard sliced at the header plane](assets/hero.png)

Every time you pull an unfamiliar checkpoint or adapter, the slowest and riskiest step happens before inference starts. A `.safetensors` file can span tens of gigabytes even though its tensor index sits at byte 8. A `.pt` archive wraps Python pickle opcodes inside a zip container. A `.tar.gz` bundle or `.whl` package carries path entries and symlinks that some extractors still resolve loosely.

`model-artifact-xray` separates artifact inspection from loading weights or touching disk. It splits inspection into three zero-execution layers.

## Layer 1 - HTTP Range header slicing and manifest diffs

A `.safetensors` file starts with an 8-byte little-endian unsigned integer (`header_size`), followed immediately by UTF-8 JSON mapping tensor names to `dtype`, `shape`, and `[begin, end]` byte offsets. Weight buffers start right after the JSON header.

Instead of pulling multi-gigabyte shards, `artifact-xray inspect` and `artifact-xray diff` issue two `Range` requests with `Accept-Encoding` set to `identity`.

1. Request `bytes=0-7` and unpack `header_size`.
2. Reject immediately if `header_size` exceeds `MAX_HEADER_BYTES` (16 MiB), exceeds shard size, or looks malformed.
3. Request `bytes=8-{8 + header_size - 1}` and parse the manifest.

In our deterministic synthetic suite, inspecting a 2,097,473-byte shard transferred 321 bytes total (8 bytes for length plus 313 bytes for JSON). Diffing that base shard against a modified 2,231,199-byte target shard transferred 736 bytes total across 4 Range requests, while reporting one modified projection slice (`layers.0.q_proj.weight` from `[256, 1024]` to `[256, 1280]`), one added row (`layers.0.extra_row.weight`), and one offset-shifted downstream weight (`layers.0.mlp.down_proj.weight`).

When a shard declares an oversized 32 MiB header bomb, `artifact-xray` closes out after reading the initial 8-byte prefix. It also validates slice geometry locally or remotely, flagging negative offsets, `begin > end`, `byte_length` mismatches against `shape * dtype`, out-of-bounds slices, and overlapping tensor intervals (`overlapping_offsets`).

## Layer 2 - Static pickletools opcode inspection

Scanning pickles safely means never importing `pickle`, `_pickle`, or `marshal`. `artifact-xray pickle-scan` uses stdlib `pickletools.genops` exclusively over raw `.pkl`/`.bin` streams or in-memory `*/data.pkl` members inside PyTorch zip archives.

Protocol 0 and 1 emit `GLOBAL` or `INST` opcodes with literal module and attribute names. Protocol 4 and 5 often push strings onto the stack (sometimes via `MEMOIZE` and `BINGET`) before invoking `STACK_GLOBAL`. The scanner maintains a symbolic stack and memo table so both direct and memo-indirected globals resolve cleanly without evaluating code. Unresolvable `STACK_GLOBAL` targets are flagged separately.

Flagged references map to three parent risk categories.

- `code-execution` covers modules like `os`, `subprocess`, `pty`, `ctypes`, `shutil`, and `EXT1`/`EXT2`/`EXT4` opcodes.
- `io-network` covers `socket`, `http`, `urllib`, `requests`, `pathlib`, `io`, and `builtins.open`.
- `dynamic-eval` covers `builtins.eval`, `builtins.exec`, `builtins.compile`, `builtins.__import__`, `importlib`, `runpy`, `types.CodeType`, and unresolvable `STACK_GLOBAL` instructions.

Benign state-dict entries such as `collections.OrderedDict` and `torch.FloatStorage` remain unflagged so normal PyTorch checkpoints stay readable.

## Layer 3 - Zero-extraction archive boundary checks

Before an archive hits an extraction helper, `artifact-xray archive-check` inspects `.zip`, `.whl`, `.tar`, and `.tar.gz`/`.tgz` headers strictly in memory.

Every member goes through five checks.

- Absolute paths starting with `/`, `\`, or Windows drive prefixes.
- Parent directory traversal (`..`) across mixed POSIX and Windows separators.
- Symlink and hardlink target escapes (`tar` `SYMTYPE`/`LNKTYPE` and `zip` `S_ISLNK` mode bits read up to 4 KiB in memory) whose normalized target resolves outside the archive root.
- Exact, normalized (`./file` vs `file`), and case-insensitive member collisions.
- Compression ratio anomalies at or above 100x on payloads of at least 64 KiB, catching synthetic decompression bombs such as a 1 MiB zero blob compressed to 1,033 bytes (1015.08x).

## Running locally

```bash
uv sync --dev
uv run artifact-xray inspect https://example.org/model.safetensors --json
uv run artifact-xray diff base.safetensors target.safetensors
uv run artifact-xray pickle-scan adapter_checkpoint.pt --json
uv run artifact-xray archive-check model_bundle.tar --json
```

All three layers emit structured JSON under `--json` and use distinct exit codes (`0` clean, `1` anomaly detected, `2` parse or fetch failure).
