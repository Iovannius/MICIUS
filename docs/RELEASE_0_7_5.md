# v0.7.5 — portability, audited templates and delivery

Integration date: 2026-12-26. This source integrates the accepted WP8 R2 and WP9 work; Git commit/tag/publication are separate user operations. Actual artifact qualification is in the accompanying delivery record.

- Debian x86_64 GCC/Clang build and exported SDK dependency handling; Clang IPO probing uses the selected LLD. Test fixtures use explicit 32-bit float bit patterns and preserve executable permissions when copying tools on POSIX.
- Audited Qwen/Llama variants and DeepSeek-R1-Distill text conversation profiles; private recognition/rendering/history modules. See the full [catalog](CHAT_TEMPLATES.md).
- Source and standard SDK use a common native Python build/install entry; shell wrappers are optional. Windows CLI uses explicit x86-64-v3, with required runtime DLL/license and no local-native ISA assumption.
- Runtime V1 ABI, all 20 public/internal include headers, 40 AI sources, 6 quant sources, 9 GGUF files and 7 session-storage sources remain byte-identical to the frozen v0.7.4/WP8 boundary. Text changes do not introduce a new numerical core ABI. Existing direct INT8 and F64 arithmetic is retained.

WP7's current joint activation-calibration recipe was rejected for inconsistent net benefit; it is not integrated or hidden behind a release option. This does not disprove every possible calibration method. No multithreaded autoregressive work, MoE architecture, tool calling, multimodal execution or arbitrary Jinja evaluator is included.

## Evidence and limits

WP8 R2: Debian 13.8/WSL2, GCC 14.2.0 and Clang 19.1.7, both numerical backends, 8 baseline/candidate configurations and 256 CTest executions. Sixteen synthetic comparisons retained same-compiler full logits; installed/relocated C/C++ clients and reduced modules passed. This qualifies the recorded Debian environment, not all Linux distributions.

WP9: targeted six-test text/session suite passed locally on Windows/Clang and on Debian/GCC. The archived real DeepSeek-R1-Distill-Qwen-1.5B Q4_K_M run passed short-session continuation, cross-process save/restore and reset. Both 32-token replies hit the cap without a closing `</think>`; real closed-thinking history normalization and long-context quality/performance remain unmeasured. Synthetic fixtures exercise closed/incomplete thinking, rollback, EOS, partial UTF-8 and changed-history KV replay.

Prior stage evidence does not automatically qualify new packaging: see the external delivery report for final ZIP extraction/build, SDK relocation, CLI dependency/ISA checks and the final Debian revalidation status. No new real-model inference is performed by packaging. v0.7.4 WP5/WP6 performance/quality numbers keep their original host/model/corpus limitations and are not v0.7.5 speedup claims.

Sources: [WP8 Debian review](evidence/WP8-DEBIAN-REVIEW.json), [WP9 Debian review](evidence/WP9-DEBIAN-REVIEW.json), [WP7 decision](evidence/WP7-DECISION.json), [v0.7.4](RELEASE_0_7_4.md).
