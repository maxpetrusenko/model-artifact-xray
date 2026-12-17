# Security policy

## Supported versions

| Version | Supported |
| --- | --- |
| 0.1.x | Yes |

## Static inspection scope

`model-artifact-xray` inspects headers, pickle opcodes, and archive directories without executing model code, importing third-party modules, calling `pickle.loads`, or extracting archive members to disk.

Keep these limits in mind when auditing untrusted files.

- Remote `safetensors` inspection trusts the HTTP server to honor `Range` requests, aborts before reading past `MAX_HEADER_BYTES` (16 MiB), and closes the connection early if a server ignores `Range`.
- Static pickle opcode scanning catches known dangerous globals (`code-execution`, `io-network`, `dynamic-eval`) and unresolved `STACK_GLOBAL` targets. Obfuscated custom deserializers or unflagged C extensions can still carry risk, so treat a clean static scan as one verification gate rather than full sandboxing.
- Archive inspection reads directory metadata and symlink payloads in memory up to strict size bounds.

## Reporting a vulnerability

If you find a parser crash, bypass, or unbounded allocation bug in `artifact-xray`, please open a private security advisory on GitHub or contact Max Petrusenko directly with a minimal non-weaponized reproducer and exact command output. Do not publish live exploit payloads against third-party repositories.
