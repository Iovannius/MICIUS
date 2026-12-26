# Audited chat-template catalog — v0.7.5

Recognition uses tokenizer family plus the exact SHA-256 of the stored template.
These are audited text-chat profiles, not arbitrary Jinja execution or proof that
every checkpoint with a listed model name was run. Aliases share template bytes.
Qwen3 reasoning-capable variants here use the existing non-thinking prompt policy.
DeepSeek covers dense R1-distilled Qwen/Llama only. Tools, multimodal input and MoE
architecture support are not implied.

| Catalog label | Tokenizer family | Exact template SHA-256 |
|---|---|---|
| SmolLM2 | smollm | `872be49dbb638044ad01b60388f48d469ff2980e5f0dccdc22ec907db54d0788` |
| Qwen2.5-GGUF-double-braces | qwen | `d5495a1e5db0611132a97e46a65dbb64a642a499421228b9c8b93229097fa9a4` |
| Qwen-Qwen3-0.6B | qwen | `87a2728cb8dc9fe424d624542f6060ec05a1d285ebbec578bb078900e33396b5` |
| meta-llama-Llama-3.1-8B-Instruct | llama | `e10ca381b1ccc5cf9db52e371f3b6651576caee0a630b452e2816b2d404d4b65` |
| meta-llama-Llama-3.2-3B-Instruct | llama | `5816fce10444e03c2e9ee1ef8a4a1ea61ae7e69e438613f3b17b69d0426223a4` |
| meta-llama-Llama-3.3-70B-Instruct | llama | `e10ca381b1ccc5cf9db52e371f3b6651576caee0a630b452e2816b2d404d4b65` |
| Qwen-Qwen3-0.6B-slice-filters | qwen | `5595e8741bb5500f9d395e05a0aefe6ca1e8d54c5dd8b98bcf7760d895fdc6e6` |
| Qwen2-Instruct | qwen | `793202280c0910ab26bc6eb57c8212c2417324c6d8c4efd0d10d59092ab3e3eb` |
| Qwen2.5-Instruct | qwen | `cd8e9439f0570856fd70470bf8889ebd8b5d1107207f67a5efb46e342330527f` |
| Qwen3-range-index | qwen | `57f1fd00f0013a2be96aa79b857391f27e23df5b5f847072b524c897e24d0361` |
| Qwen3-Instruct-2507 | qwen | `64f85b198065d0fba2a81f37e10ed68161ce2c19a754c7100e67e0ca2ee9c326` |
| DeepSeek-R1-Distill-Qwen | qwen | `56a1447ad31926fdc21fb07e56e5642bd9c850c4f52d8c8af7bbe5f079a84f5f` |
| DeepSeek-R1-Distill-Llama | llama | `56a1447ad31926fdc21fb07e56e5642bd9c850c4f52d8c8af7bbe5f079a84f5f` |
| Qwen2.5-Math-Instruct | qwen | `c564d12c9977b8942423753b0c409a11f50142508ced170e9fe1c2f5b803cf70` |
| Llama-3.0-Instruct-Nous-mirror | llama | `ba03a121d097859c7b5b9cd03af99aafe95275210d2876f642ad9929a150f122` |

There are 15 labels, 13 unique hashes and 14 family/hash combinations. Llama 3.1
and 3.3 share a hash; the two DeepSeek families share template text but use distinct
tokenizer bindings. Qwen3-Instruct-2507 has no forced thinking prefix. Llama 3.0
uses the audited Nous mirror's exact template and whitespace rules.

Tests retain the independent catalog prompt/token cases and cross-process sessions.
WP9 adds 20 independent Jinja-oracle cases, 26 negative cases, both DeepSeek
tokenizer families, closed/incomplete thinking, cancellation, rollback, reset and
partial UTF-8. Actual DeepSeek 1.5B short-session acceptance did not reach a closing
thinking tag; real closed-thinking replay/quality is still an explicit limitation.

Frozen catalog/oracle data: [existing catalog](../tests/text/template-catalog.json),
[WP9 additions](../tests/text/wp9-catalog.json), [WP9 oracle](../tests/text/wp9-oracle.json).
