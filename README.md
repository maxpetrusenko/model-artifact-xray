# model-artifact-xray

![model-artifact-xray overview](./docs/assets/hero.png)

![artifact-xray multi-lane replay](./docs/assets/xray-demo.gif)

Full video replay (`docs/assets/xray-demo.mp4`).

`artifact-xray` inspects ML model files without downloading tensor weights, importing pickle deserializers, or writing extracted archive members to disk.

## Why inspect before downloading or loading

Model weights live behind multi-gigabyte `.safetensors` shards, PyTorch `.pt` zip containers, and `.tar.gz` or `.whl` archives. Downloading entire weights just to compare tensor shapes wastes gigabytes of bandwidth, and calling `pickle.load` or naive archive extractors executes untrusted inputs before you inspect them.

`artifact-xray` reads only byte ranges, static opcodes, and in-memory archive headers.

## Measured HTTP Range proof

All numbers below come directly from running the deterministic fixture suite in `results/demo_xray.json` against an in-process `127.0.0.1` HTTP `Range` (`206 Partial Content`) server.

| Check | Shard or artifact bytes | Bytes transferred | Observed result |
| --- | --- | --- | --- |
| `inspect` (`base.safetensors`) | 2,097,473 B (2.00 MiB) | 321 B (`bytes=0-7`, `bytes=8-320`) | 3 tensors verified, `valid=true` |
| `diff` (`base` vs `target`) | 4,328,672 B (4.13 MiB) | 736 B across 4 Range calls | 1 modified slice, 1 added row, 1 shifted offset |
| `inspect` (`overlap.safetensors`) | 2,097,152 B (2.00 MiB) | 167 B (`bytes=0-7`, `bytes=8-166`) | Caught `overlapping_offsets` on `[256, 768]` |
| `inspect` (`header_bomb.safetensors`) | 2,097,152 B (2.00 MiB) | 8 B (`bytes=0-7` only) | Aborted 32 MiB declared header (`> 16 MiB` limit) |

## Inspection capabilities

### Safetensors Range manifest and diff (`safetensors.py`)

- Sends `Range: bytes=0-7` with `Accept-Encoding: identity` to unpack the 8-byte little-endian header length before issuing `Range: bytes=8-{8 + hdr_len - 1}`.
- Enforces `MAX_HEADER_BYTES = 16 * 1024 * 1024` (16 MiB) before allocating header buffers or requesting the JSON manifest.
- Validates `data_offsets` for negative indices, `begin > end`, `byte_length != prod(shape) * dtype_size`, out-of-bounds slices against shard length, and overlapping tensor intervals.
- Diffs two local or remote manifests (`diff_manifests`), separating modified tensors (`dtype`, `shape`, `byte_length`), added or removed keys, and downstream `offset_shifted` weights.

### Static pickle opcode audit (`pickle_audit.py`)

- Walks bytecode strictly with stdlib `pickletools.genops`. Neither `pickle` nor `marshal` is imported anywhere in the package.
- Supports raw `.pkl` or `.bin` files alongside PyTorch zip archives (`.pt`, `.pth`, `.ckpt`), reading inner `*/data.pkl` entries in memory without writing to disk.
- Simulates a symbolic stack and memo table (`MEMOIZE`, `BINGET`, `BINPUT`) to resolve `STACK_GLOBAL`, `GLOBAL`, and `INST` pairs and flags hits under `code-execution`, `io-network`, and `dynamic-eval`.

### Zero-extraction archive check (`archive_audit.py`)

- Audits `.zip`, `.whl`, `.tar`, and `.tar.gz`/`.tgz` directory headers without extracting members to disk.
- Catches absolute paths, `..` traversal across POSIX and Windows separators, tar `SYMTYPE`/`LNKTYPE` and zip `S_ISLNK` symlink escapes, normalized duplicate member collisions, and compression ratio anomalies at or above 100x (`1015.08x` caught on `zeros_blob.bin` in `results/demo_xray.json`).

## CLI usage

```bash
uv sync --dev
uv run artifact-xray inspect https://example.org/model.safetensors --json
uv run artifact-xray diff base.safetensors target.safetensors
uv run artifact-xray pickle-scan adapter_checkpoint.pt --json
uv run artifact-xray archive-check model_bundle.tar --json
```

Exit codes separate clean scans (`0`), detected findings or anomalies (`1`), and fetch or parse failures such as `header_too_large` (`2`).

## Development

```bash
uv run ruff check src/ tests/ scripts/
uv run pytest -v
uv run python scripts/generate_demo_results.py
```

## License

MIT License (2026 Max Petrusenko). See `LICENSE` and `SECURITY.md`.
