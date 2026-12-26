# Build and configuration — v0.7.5

The native Python driver is `scripts/build_release.py`; `--help` lists its options. It is equally callable from PowerShell, CMD or a Linux shell. The `.sh` wrappers are optional Bash 3.2+ conveniences; no named terminal product is required. Python 3.10+, CMake 3.24+, Ninja, pkg-config and a C++20 toolchain are required. Configure with fresh output directories when changing compilers/backends. Tools and dependency libraries must come from a compatible native environment.

## Toolchains

Windows qualification uses MSYS2 CLANG64: Clang 22.1.8, UCRT, libc++, LLD, CMake 4.4.2, Ninja 1.13.2, Python 3.14.7 and PCRE2-8. MINGW64 normally denotes GCC/libstdc++/MSVCRT; it is not the name of this verified Clang environment. Git Bash can launch these native tools with a suitable PATH but does not provide the compiler by itself. Windows GCC/MSVC are not release-qualified. Existing low-level CMake branches are not proof of support.

Debian qualification uses GCC 14.2.0 and Clang 19.1.7. Install dependencies with your package manager, for example on Debian:

```bash
sudo apt update
sudo apt install python3 build-essential cmake ninja-build pkg-config libpcre2-dev libssl-dev
sudo apt install clang lld llvm
```

The second install command is needed for the Clang configuration, not the GCC-only path. Current qualified versions are validation points; no lower compiler-version boundary has been experimentally established. Compiler acceptance additionally requires C++20 and a working IPO/LTO probe. Python uses `Path.write_text(newline=...)` (3.10+); CMake's selected-linker IPO probe needs CMP0138 (3.24+). No third-party Python package is required for build or contract tests; frozen oracle data is included.

## Commands

```text
python scripts/build_release.py --backend both
python scripts/build_release.py --compiler clang --backend both
```

On Linux use `python3` if necessary. On Windows, add `--toolchain-bin C:/msys64/clang64/bin` if the native tools are not on PATH. Default output is `build/<system>-<compiler>-<backend>/`, `sdk/INT8/` or `sdk/F64/`, and `micius_cli/` or `micius_cli-f64/`. Existing paths are never overwritten. Logs and receipts stay beside the build. `--jobs 4` parallelizes compilation, not inference.

The script verifies source bytes, checks actual backend/ISA/IPO/LLD choices, runs the full contract suite, installs the SDK, copies Windows non-system DLLs with licenses, and executes the prepared CLI with a clean PATH on Windows. Linux keeps normal shared system dependencies. No real model is loaded automatically.

Presets remain available: `int8-release-windows`, `f64-reference-windows`, `int8-debian-gcc`, `f64-debian-gcc`, `int8-debian-clang`, `f64-debian-clang`. With tools on PATH:

```bash
cmake --preset int8-debian-gcc
cmake --build --preset int8-debian-gcc
ctest --preset int8-debian-gcc --output-on-failure
cmake --install build/int8-debian-gcc --prefix sdk/INT8
```

The full driver requires successful LTO and, for Clang, LLD; it refuses a silent fallback. Direct/custom CMake configurations remain possible but have their own validation scope. Presets and Python default Windows builds use `ARCH=x86-64-v3`; Linux uses `ARCH=x86-64` with explicit AVX2/FMA. `--arch native` is a local opt-in and is not the distributable Windows target. AVX2 alone does not identify all x86-64-v3 prerequisites. Debug metadata is optional (`MICIUS_DEBUG_METADATA=ON`); packaged binaries omit it.

## Modules and numerical profiles

INT8 keeps v0.7.4 DIRECT block32 A8 preparation, integer Q4_K/Q6_K dot products and ordered F64 scaling. F64 keeps REFERENCE. Q8_0 and other tensor consumers are unchanged. Fast-math and VNNI stay disabled in the qualified INT8 profile. No calibration branch was added.

`MICIUS_PARSER_LLAMA/QWEN2/QWEN3` independently select parsers. `MICIUS_ENABLE_TEXT=OFF` removes text/session (including templates); `MICIUS_BUILD_CLI=OFF` removes the CLI. `MICIUS_BUILD_SANDBOX=OFF` removes the optional stress program. Sampling is independently linkable. Examples and installation targets are described in [SDK.md](SDK.md).

For a reduced library build, use a fresh CMake directory with `BUILD_TESTING=OFF`, `MICIUS_BUILD_CLI=OFF`, `MICIUS_BUILD_SANDBOX=OFF`, `MICIUS_ENABLE_TEXT=OFF` and all three parser options OFF. This is an advanced CMake configuration, not the full CLI driver.

Snapshots retain conservative compiler/source/options identities. Changing the version, compiler, backend or flags can reject old snapshots even though the public C ABI is unchanged. Retain the original binary for old sessions.

Official toolchain references: [MSYS2 environments](https://www.msys2.org/docs/environments/), [GCC x86 target options](https://gcc.gnu.org/onlinedocs/gcc/x86-Options.html), [CMake CMP0138](https://cmake.org/cmake/help/latest/policy/CMP0138.html).
