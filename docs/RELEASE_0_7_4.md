# MICIUS v0.7.4

封装日期：2026-12-14。此源码包纳入已完成 WP5 验收及 WP6 集成验收的 direct 消费路径。Git 主线更新、提交、标签与远端发布由使用者完成；本地交付核验不代表这些操作已经执行。

## 本版变化

新建严格 INT8 配置默认 `MICIUS_QK_BACKEND=DIRECT`：Q4_K/Q6_K 原始整数权重与共享 block32 A8 激活做整数点积，再按各自 scale/min 进行有序 F64 缩放与累计。原 GGUF 权重保留，不创建整模型 Q8/F32/F64 副本。F64 后端继续使用 REFERENCE；INT8 也可显式选择 REFERENCE。数值契约见 [QK_DIRECT.md](QK_DIRECT.md)。

`src/`、`include/` 与已验收 WP6 完全相同；正式版只调整版本元数据、发行校验和文档。runtime V1 ABI 保持 `0x00060003`，core、quant、GGUF、三个 parser、text、sampling、session 分层保持不变。源码 CTest 纳入独立整数契约及 guard-page 检查。

Q8_PANEL 重量化路线未晋升，CMake 拒绝选择；封存私有实现保持原字节，避免将算法清理混入本次集成。联合激活校准、新公共核心 ABI、多线程、通用 Q8 后端优化和更多模板支持均后置。

## 已有实机证据

WP5：`wp5-direct-20261211-085924-133c7578`，84 完整组，`BOUNDED_ACCEPTANCE_SCREEN_PASS`。下表为同一 GGUF 的 direct 与前代 REFERENCE 消费器比较；时间比为成对时间比的中位数。

| 固定 Q4_K_M 模型 | 短 decode 加速 | prefix512 decode 加速 | 32,768 目标 PPL 变化 |
|---|---:|---:|---:|
| Llama-3.2-1B-Instruct | 10.3828× | 9.5808× | +0.066043% |
| Qwen3-0.6B | 10.4867× | 7.6007× | +0.040970% |

WP6：`wp6-direct-20261213-231522-5137310d`，56 完整组，`INTEGRATION_ACCEPTANCE_SCREEN_PASS`。FULL 已独立解压复算，不读取模型、不重新推理。38 个运行时编译单元的标志除状态身份外一致，运算源文件及公共头文件一致。4 组短锚点、2 组长轨迹、8 组跨四类语料的质量桥接（每模型 512 目标）、8 组持久会话及双向跨状态拒绝通过。

| 模型 | 场景 | 集成版 ms/token 中位数 | selected/integrated 成对时间比 |
|---|---|---:|---:|
| SmolLM2 Q8_0 | short | 18.0544 | 0.995988 |
| Qwen2 Q8_0 | short | 73.4687 | 1.003780 |
| Llama3 Q4_K_M | short | 101.4284 | 1.002949 |
| Llama3 Q4_K_M | prefix512 | 108.8226 | 0.997405 |
| Qwen3 Q4_K_M | short | 53.0942 | 1.006090 |
| Qwen3 Q4_K_M | prefix512 | 73.4114 | 0.999860 |

WP6 证明集成保留已有收益，不是一次新加速。不能把这两次验收改称最终正式版的重新实机采样，也不能据此声称与 Q8_0、llama.cpp、任意模型/硬件等价。质量结论限于固定语料；WP6 桥接不替代 WP5 的 32,768 目标验收。聊天延迟为辅助记录，不是多轮 TTFT 性能门槛。

[WP5 证据](evidence/WP5-DIRECT-ACCEPTANCE.json) · [WP6 复核摘要与归档散列](evidence/WP6-INTEGRATION-ACCEPTANCE.json)。最终 ZIP 解压重建、SDK、CLI 及合成输出桥接的结果在包外 `MICIUS-0.7.4-DELIVERY.json` 中，避免循环封装身份。

## 构建与兼容

解压源码，在 Git Bash 中执行 `bash scripts/build-cli.sh`，随后运行 `./micius_cli/micius_cli.exe`。此入口保留同名旧目录并拒绝覆盖；需要先将旧 `build-cli-int8/`、`micius_cli/` 保存到其他目录。F64 用 `bash scripts/build-f64-reference-windows.sh`。模块和安装说明见 [构建文档](BUILD_AND_CONFIGURATION.md)。

二进制使用 Windows Clang64、`ARCH=native`、严格浮点和 ThinLTO，INT8 禁用 VNNI；换 CPU/工具链应重新构建。SDK 的 INT8/F64 前缀不可混用。Q4_K_M 是混合配方，其他张量仍使用原消费器；`gguf_q4_q6_a8_integer` 表示已绑定合格 QK 矩阵的 direct 路径。

公共 ABI 不变不等于快照可跨版本恢复。WP5、WP6 RC 和最终发行的保守数值身份不同；旧会话应配原程序保留，不改写身份、绕过校验或删除旧会话。用户手动合入源码后先执行 `python -B scripts/verify_release.py`；模型、会话、构建目录、SDK 和实验结果不纳入源码提交。
