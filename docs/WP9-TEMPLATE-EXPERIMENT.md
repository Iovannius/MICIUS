# WP9 模板实验状态

2026-12-22：基于 WP8 R2 的未发布候选，仅扩展文本模板与相关会话处理。

- 新增 DeepSeek-R1-Distill-Qwen、DeepSeek-R1-Distill-Llama、Qwen2.5-Math-Instruct、Llama 3.0 Instruct（固定 Nous 镜像模板）四个配置，共三个新模板哈希。
- 新增私有 `ChatTemplate.cpp` 和 `ChatHistory.cpp`，仍由 `micius_text` 目标管理。分词、模板目录、会话执行保持各自职责。
- DeepSeek 按模板处理历史思考段；仅在历史 token 改变时重建 KV。取消与失败保留已提交历史及 RNG。
- 公共头文件、AI/量化算术、GGUF parser、session 存储源码与 WP8 R2 逐字节一致。核心 ABI、单线程边界不变。
- 实验验收入口位于外层 `scripts/run-wp9-templates.sh`，只做一个 INT8 配置及六项定向检查。这里保留的旧发布与验收文档是历史记录，不代表本候选已发布或完成全平台验收。

上游精确模板字节和合成参考向量分别位于 `tests/text/wp9-catalog.json`、`tests/text/wp9-oracle.json`。模板兼容不推导出新模型架构支持，也不构成真实模型质量、速度或所有 GGUF 转换的兼容性承诺。
