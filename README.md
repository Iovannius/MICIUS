# MICIUS v0.7.5

MICIUS is currently a single-threaded GGUF inference runtime with modular C interfaces, UTF-8 text chat, persistent KV/context snapshots and per-conversation sampling. v0.7.5 improves Debian x86_64 portability and expands the audited Qwen/Llama chat templates, including DeepSeek-R1 distilled dense models. It retains v0.7.4's direct INT8 Q4_K/Q6_K arithmetic, established Q8_0 paths and F64 reference. Runtime V1 remains `0x00060003`.

[Release notes](docs/RELEASE_0_7_5.md) · [Build and SDK](docs/BUILD_AND_CONFIGURATION.md) · [Supported templates](docs/CHAT_TEMPLATES.md) · [Documentation](docs/README.md)

## Build and start

Extract the source package or use a repository checkout. Run from its root, with the required native tools on PATH:

```text
python scripts/build_release.py
```

Use `python3` on systems where that is the Python 3 command. On Windows, `py -3 scripts/build_release.py` also works with an installed native Python. PowerShell, CMD and Linux shells can invoke this entry; Git Bash and MSYS2 Bash remain usable options. The optional `bash scripts/build-cli.sh` wrapper requires Bash 3.2+; **Bash is not required by the Python or CMake entry**.

The driver prints requirements and detected versions, verifies the source inventory, builds INT8, runs the contract tests, installs `sdk/INT8/`, and prepares `micius_cli/`. Existing output directories are preserved; use new `--build-root`, `--prefix` and `--cli-root` paths, or save/rename prior outputs before rebuilding. `--jobs` controls compilation parallelism only. There is no model download or automatic real-model sampling.

Windows: run `.\micius_cli\micius_cli.exe`. Linux: run `./micius_cli/micius_cli`. Build both numerical profiles with `--backend both`; F64 installs separately under `sdk/F64/`, with CLI in `micius_cli-f64/`.

| Requirement | Windows x64 | Linux x86_64 (qualified on Debian) |
|---|---|---|
| Compiler | Native Clang/LLVM, MinGW-w64 target, UCRT/libc++; validated **MSYS2 CLANG64** | GCC or Clang, C++20 standard library |
| Qualified compiler versions | Clang 22.1.8 | GCC 14.2.0; Clang 19.1.7 |
| Build tools | Python **3.10+**, CMake **3.24+**, Ninja, pkg-config | Same |
| Dependencies | PCRE2-8 development package; LLD/LLVM tools | PCRE2-8 and OpenSSL Crypto development packages; LLD for Clang |
| Default CPU target | **x86-64-v3** | x86-64 plus explicit **AVX2/FMA** |

The compiler must support C++20, the selected `-march` and LTO. Listed compiler versions are actual validation points, not a claim that every older version fails. The Python minimum reflects the test/driver APIs; CMake 3.24 is needed for the selected-linker IPO probe. MINGW64 is a GCC-based MSYS2 environment and is not synonymous with CLANG64. Windows GCC/MSVC, macOS and ARM are outside this release's qualified scope.

If needed, use `--toolchain-bin C:/msys64/clang64/bin`; this is an example installation path, not a fixed dependency. Linux selects GCC by default; `--compiler clang` selects Clang/LLD. [Dependencies and native installation](docs/BUILD_AND_CONFIGURATION.md)

## SDK and ready-to-run Windows CLI

The **standard SDK** uses the same headers, CMake targets, examples and native build entry on Windows and Linux. It includes the sealed source for rebuilding both backends, plus Windows CLANG64 prebuilt prefixes. Native libraries are OS/toolchain-specific; Windows PE/COFF libraries are not Linux ELF libraries. On Linux, build/install the native prefixes from the SDK source. INT8 and F64 must use separate prefixes. [SDK guide](docs/SDK.md)

The separate Windows CLI ZIP contains `micius_cli.exe`, its required PCRE2 DLL, licenses and a build receipt. It needs neither Python nor a compiler nor Bash to run. It targets **the full x86-64-v3 feature set**, including AVX2/FMA/BMI/BMI2/F16C/LZCNT/MOVBE and OS-enabled AVX state, rather than the packaging machine's `native` ISA. It is not for every x64 or every AVX2-only CPU. No model or user conversation is included.

## Models and conversations

```text
load "models/model.gguf"
chat
```

At `You:`, enter a message. `:config`, `:reload`, `:save`, `:reset` and `:exit` keep their existing meanings; `chat list` and `chat resume ID` reopen saved conversations. `:log start "session.txt"` / `:log stop` control a readable transcript. Relative paths use the process working directory; `MICIUS_CACHE_ROOT` selects the cache root.

Dense `llama`, `qwen2` and `qwen3` parsers accept structurally compatible models. Native per-tensor F32/F16/Q8_0/Q4_K/Q6_K weights remain supported; no full-model Q8 conversion occurs. Chat support additionally requires a compatible tokenizer and an audited template hash. The catalog contains **15 model/template labels, 13 unique template hashes**; aliases do not imply that every named checkpoint was run. DeepSeek support covers R1-distilled Qwen/Llama dense models, not the original DeepSeek MoE architecture. Arbitrary Jinja, tools and multimodal chat are outside scope.

DeepSeek history removes completed earlier thinking segments according to its audited template. Changed retained tokens cause KV reconstruction before the next turn; unchanged tokens keep the incremental path. Cancellation/failure rolls back to the previous committed conversation. This behavior has synthetic coverage; the recorded real 1.5B DeepSeek run only established short-session save/resume/reset, with both replies capped before `</think>`.

Public ABI stability does not guarantee saved-session portability. Restore requires matching model, capacity and numerical build/backend; keep the prior executable and session data when upgrading. Do not edit state identities to force a restore.

## Validation and modules

Debian GCC/Clang portability was qualified in WP8 R2 across both backends, with SDK relocation, independent C/C++ clients and synthetic logits comparisons. WP9 passed targeted Windows and Debian/GCC template tests and the bounded real DeepSeek session check. Final archive-specific results and any pending final Debian checks are stated in the accompanying delivery report, not inferred from parent-stage results.

Joint Q4/Q6 activation calibration was evaluated and rejected for this version: its benefit was inconsistent and did not justify the cost. Its implementation is absent from the candidate. There is no new core ABI, multithreaded autoregressive inference or new general performance/quality claim. v0.7.4's bounded WP5/WP6 evidence remains historical evidence for the unchanged arithmetic.

CMake exports `MICIUS::core`, `quant`, `gguf`, `parser_llama`, `parser_qwen2`, `parser_qwen3`, `text`, `sampling` and `session` (all with the `MICIUS::` namespace). Parsers are independently linkable; sampling does not depend on the inference core. Template recognition, rendering and history normalization are private text modules. [C file client](examples/file-consumer/model_probe.c) · [Session client](examples/session-consumer/session_probe.c)

[v0.7.4 history](docs/RELEASE_0_7_4.md) · [Direct numerical contract](docs/QK_DIRECT.md) · [License](LICENSE)
