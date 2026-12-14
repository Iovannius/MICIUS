# Q4_K/Q6_K direct numerical contract

v0.7.4 selects DIRECT by default in fresh strict INT8 builds. This is the same
WP4/WP5 direct arithmetic contract; F64 retains REFERENCE. No new public C ABI.

## 共享激活准备

每 32 个 F32 激活使用现有 `PrepareW8A8Input`，double scale，round-to-nearest ties-to-even，整数范围 [-127,127]。不新增第二套激活量化规则。Q/K/V 对相同 norm 输出准备一次，gate/up 准备一次；O、down 和 output 分别准备。每次 Begin 明确作废前一份准备结果，不以地址相同判断输入未变。

MXCSR 控制位固定 0x1f80：RNE、FTZ/DAZ OFF；异常状态位可以变化。新消费器拒绝不符合控制契约的输入。数值先由绑定检查，再由准备/消费端防护。

## DIRECT

Q4_K 原始整数 q∈[0,15]、分组 scale/min 保持原样。每组 32：

`sA * (F64(dot(q,z)) * F64(F32(d*scale)) - F64(sum(z)) * F64(F32(dmin*min)))`

按原分组顺序累计 F64。dot 与 sum 都是整数，原始权重不经过二次 Q8 重量化。该仿射表达式没有逐元素 F32 权重舍入，且激活成为 A8，因此它是新的近似契约，不承诺与原逐元素 F32 解码/F64 求和逐位相同。

Q6_K 原始有符号码 [-32,31] 保持原样；每 16 元素使用自己的 signed scale。两组 16 共享对应 block32 的激活 scale，分别做整数点积和 F64 缩放，按低半/高半顺序累计。不能把两个不同权重 scale 合并成一个 block32 scale。

共享 AVX2 `DotPartials` 来源于现有 I13 实现，位于私有 `src/integer/ByteDot.h`，I13 自身转调同一实现。A8 不取 -128，权重在 [-128,127] 时相邻乘积绝对和 ≤ 32512，低于 maddubs 的有符号 16 位饱和上限。Q4 每组 |dot32| ≤ 60960；Q6 每半组 |dot16| ≤ 65024。采用整数 INT32 结果，独立测试用 INT64 计算，不依赖浮点反量化 oracle。

四行输出在 AVX2 F64 lanes 累计；不足四行时只重复读取有效末行，且只写有效输出。guard-page 测试覆盖行尾与块尾越界。


## Integration boundary

quant/IntegerConsumer owns low-bit consumption. AI/QKExecution owns shared A8
preparation and dispatch. GGUF owns validation/topology/mapped weights. No reverse
quant-to-core dependency or new format-specific public API is introduced.

Existing generic non-QK matrices retain their prior consumer. Q4_K_M is a mixed
format recipe; inspecting the actual bound path remains necessary. Joint calibration
and requantization have not been adopted. See RELEASE_0_7_4.md for evidence scope.
