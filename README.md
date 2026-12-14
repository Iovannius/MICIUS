# MICIUS v0.7.4

MICIUS is a single-threaded GGUF inference runtime with modular C interfaces, UTF-8 text chat, persistent KV/context snapshots and per-conversation sampling. v0.7.4 makes the accepted direct integer Q4_K/Q6_K consumer the default in strict INT8 builds, retaining native mixed GGUF weights, the established Q8_0 paths and the F64 reference. Runtime V1 remains `0x00060003`.

[Release notes / 中文](docs/RELEASE_0_7_4.md) · [Current status](docs/CURRENT_STATUS.md) · [Documentation](docs/README.md)

## Build and start

Extract the source ZIP; the top-level directory may be renamed to `MICIUS/`. In Git Bash, from that directory:

```bash
bash scripts/build-cli.sh
./micius_cli/micius_cli.exe
```

The script verifies source identity, builds INT8 and runs all **35** synthetic/contract tests, then creates `micius_cli/` containing the executable, required runtime DLL, licenses and a build receipt. Existing `build-cli-int8/` and `micius_cli/` directories are preserved; save or rename them before a fresh build. Models and conversations stay in their own directories. Build outputs and the local `micius_cli.zip` demo are ignored by Git.

Requirements: Windows x64, MSYS2 Clang64, CMake ≥ 3.21, Ninja, Python 3.8+, pkg-config and PCRE2-8. Scripts default to `/c/msys64/clang64/bin`; override with `MICIUS_CLANG64_BIN`. Binaries target the build machine's CPU. The separate F64 reference uses `bash scripts/build-f64-reference-windows.sh` and has **28** tests. [Build and SDK instructions](docs/BUILD_AND_CONFIGURATION.md)

## Models and conversations

```text
load "models/qwen2.5-1.5b-instruct-q8_0.gguf"
chat
```

Enter text at `You:`; replies follow `Assistant:`. `:config`, `:reload`, `:save`, `:reset` and `:exit` retain their v0.7.2 meanings. Use `chat list` and `chat resume ID` to reopen saved conversations. `:log start "session.txt"` / `:log stop` control a separate readable transcript.

Model content hashes select `.micius-cache/<model-sha256>/contexts/<id>/`, containing `sampling.conf` and `kv/chat.mcs`. Relative paths use the process working directory; set `MICIUS_CACHE_ROOT` when needed. Restore requires matching model, capacity and numerical build/backend. Cross-version or arbitrary-build snapshot migration is not promised; retain the previous executable and session data when upgrading.

Parsers accept structurally compatible dense `llama`, `qwen2` and `qwen3` models independently of publisher. Q4_K_M files are interpreted per tensor type: F32, F16, Q8_0, Q4_K and Q6_K. Eligible Q4_K/Q6_K matrices use shared block32 A8 preparation, AVX2 integer dot products and ordered F64 scaling/accumulation. Original packed weights remain unchanged; no full-model Q8 conversion or additional weight copy is created. Other tensor types keep their existing consumers. F64 builds and an explicit `MICIUS_QK_BACKEND=REFERENCE` retain block dequantization. [Direct numerical contract](docs/QK_DIRECT.md) Original supported Q8 models retain their established numerical paths. MoE, hybrid attention and unsupported execution semantics are rejected. A loadable model may still have an unsupported tokenizer or chat template. [Exact support boundaries](docs/M4-DENSE-GGUF-AND-WEIGHTS.md)

## Validation and modules

WP5 accepted direct against the previous consumer on the same fixed Llama-3.2-1B-Instruct and Qwen3-0.6B Q4_K_M files: paired short-decode speedups 10.3828× and 10.4867×, with PPL changes +0.066043% and +0.040970% over 32,768 fixed targets per model. WP6 passed 56 integration groups, retaining the selected direct outputs and performance. These are bounded results on the tested host/corpus, not comparisons with Q8_0, other engines or all hardware. [Evidence and limitations](docs/RELEASE_0_7_4.md)

Source and SDK qualification uses synthetic models and archived actual-model evidence. Historical `run_m4_selected.sh` remains an optional operator-run protocol; it is not the WP5/WP6 acceptance suite and is not required for building this release. Joint calibration and a new public core ABI remain deferred.

CMake exports `MICIUS::core`, `MICIUS::quant`, `MICIUS::gguf`, `MICIUS::parser_llama`, `MICIUS::parser_qwen2`, `MICIUS::parser_qwen3`, `MICIUS::text`, `MICIUS::sampling` and `MICIUS::session`. Parsers are independently linkable; sampling does not depend on the inference core. [File client](examples/file-consumer/model_probe.c) · [Session client](examples/session-consumer/session_probe.c)

[v0.7.3 history](docs/RELEASE_0_7_3.md) · [INT8 research ledger](docs/INT8_EXPERIMENT_LEDGER.md) · [License](LICENSE)
