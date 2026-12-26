# Standard SDK — v0.7.5

The SDK ZIP contains `source/` (the sealed portable source), `examples/`, `build-sdk.py`, and `prebuilt/windows-clang64-x86-64-v3/INT8/` and `F64/`. Each native prefix has the same `include/`, `lib/`, `lib/cmake/MICIUS/`, `bin/` layout and a build receipt. API and functionality are shared across OSes; native object formats and runtime libraries are not interchangeable. No Linux binary is claimed to be a Windows library renamed.

Run at the SDK root, using the toolchain requirements in [BUILD_AND_CONFIGURATION.md](BUILD_AND_CONFIGURATION.md):

```text
python build-sdk.py --backend both
```

Linux defaults to GCC; add `--compiler clang` for Clang/LLD. On Windows use native Python (`python` or `py -3`) and compatible CLANG64 tools; `--toolchain-bin` is optional. Native outputs go to `native/<system>-<compiler>/INT8/` and `F64/`. Build logs go to `build/`. Existing outputs are preserved. This runs the same source verification and contract suite as a source build. Bash is optional.

Use a single native backend prefix per application. For an external CMake project:

```cmake
find_package(MICIUS 0.7.5 CONFIG REQUIRED COMPONENTS core gguf parser_qwen3)
target_link_libraries(your_target PRIVATE MICIUS::core MICIUS::gguf MICIUS::parser_qwen3)
```

Pass `-DCMAKE_PREFIX_PATH=/path/to/INT8` when configuring the consumer, or set `MICIUS_DIR` to its `lib/cmake/MICIUS`. Examples cover file, text, sampling and session clients. C clients use a C++ linker for the static libraries. Runtime ABI is still `0x00060003`.

Prebuilt Windows archives use Clang 22.1.8 ThinLTO and libc++; use a matching CLANG64/LLD toolchain. They are not qualified for MSVC or GCC linking. Rebuild from the supplied source for another qualified toolchain/OS. External text/session clients need PCRE2 development files; Linux file loading needs OpenSSL Crypto. Independent core/sampling clients do not need text/tokenizer dependencies. Runtime DLLs accompany the prebuilt CLI, while linking development clients still requires the development environment.

`python source/scripts/qualify_sdk.py --prefix <native-prefix> --compiler clang` checks relocation and independent C/C++ module linking without a real model. With `--build-dir <build-directory>`, it also compares installed and source synthetic logits. For Linux use `--compiler gcc` or `clang`. This writes evidence in a fresh scratch directory and prints its location; no production model or conversation is touched.

Public headers, arithmetic, parser and session-storage sources remain unchanged from v0.7.4. New templates live in private text modules. A stable public ABI is not a promise that saved sessions migrate between builds.
