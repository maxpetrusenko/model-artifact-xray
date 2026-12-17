# X post drafts (held unposted)

Media attachment for each option uses `docs/assets/xray-demo.mp4`.

## Option 1 - Zero-download Range thread (inspired by @unifiedenergy11)

Post 1/3
Model shards are 2 GB+ files, yet the entire `.safetensors` tensor table sits in the first few hundred bytes.

`artifact-xray` sends two HTTP `Range` requests (`0-7`, then `8..8+hdr_len-1`), diffs two shards in 736 bytes instead of 4.3 MB, and refuses headers over 16 MiB after reading 8 bytes.

Post 2/3
A lot of weight audits still download full checkpoints first or skip `.pt` and `.tar` checks until load time.

We paired Range header slicing with two zero-execution checks:
- `pickletools.genops` opcode scanning across `.pkl` and PyTorch zips (never calls `pickle.loads`)
- in-memory zip/tar member validation for `..` traversal, symlink escapes, duplicates, and 100x+ ratio anomalies

Post 3/3
On our synthetic 2 MiB shard pair, `inspect` read 321 bytes and caught an overlapping tensor slice (`[256, 768]` inside `[0, 512]`). A 32 MiB declared header bomb aborted at 8 bytes.

MIT licensed CLI, zero heavy dependencies (`pydantic` + Python stdlib).

## Option 2 - Deadpan one-liner (@craigweiss style)

Downloading 40 GB of weights just to check if one projection tensor changed shape is a weird way to read 736 bytes of JSON.

## Option 3 - Max lowercase build note

built a small zero-execution scanner for model drops (`artifact-xray`).

reads `.safetensors` manifests and diffs over HTTP `Range` without touching weight bytes (321 B to inspect a 2 MiB shard, 8 B abort on a 32 MiB header bomb), walks pickle opcodes with `pickletools.genops` only, and flags zip/tar traversal + symlink escapes in memory.
