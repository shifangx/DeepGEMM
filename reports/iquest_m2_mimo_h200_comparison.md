# IQuest-M2 与 MiMo-V2-Flash 8×H200 性能对比

[8K Prefill 算子耗时](8k_prefill_forward_analysis_tp8_sp_ep8_deepgemm.md) ·  [复现步骤](../README.md)

已在 **8×H200** 上用完整 88 层 IQuest‑M2、BF16 dummy 权重跑完 MiMo 的两组 decode 扫描，以及 4K–128K 的 prefill 测试。

**16K 输入、全机并发 32、双方关闭 MTP 时，IQuest 纯 TP8 实测 781 输出 token/s，TP8+EP8 为 737，MiMo 官方结果为 1,978。** 单请求分别是 **24.4、23.0、61.8 token/s**。在这组负载上，MiMo 的整机吞吐是 IQuest 纯 TP8 的 **2.53 倍**。IQuest 使用定制 vLLM、DP1、注意力 TP8，MiMo 使用优化版 SGLang、DP2、注意力 TP4、EP8。这组数字反映两套部署的差距。 [小米与 SGLang 官方基准](https://www.lmsys.org/blog/2025-12-16-mimo-v2-flash/)

同为 16K 输入、全机并发 32、关闭 MTP，IQuest TP8+SP+EP8 实测 **850 输出 token/s**（单请求 26.6 token/s）。这组复测使用 6K Prefill 分块启用动态 SP，稳态 Decode 仍由完整 CUDA Graph 回放。采用与原扫描相同的 4K 分块时，实测为 835.0 输出 token/s。 [查看 Decode 测量口径](#sp-decode-测量口径)

IQuest TP8+SP+EP8+DeepGEMM 在 16K、并发 32、无 MTP 的并发扫描中实测 **864 输出 token/s**（单请求 27.0 token/s）。 [查看 DeepGEMM Decode 测量口径](#deepgemm-decode-测量口径)

## Decode · 固定 16K 输入，增加并发

每格依次为 **整机输出 token/s / 单请求输出 token/s**。IQuest 开启完整 CUDA Graph 回放、批量稀疏注意力和分片 indexer。原有 IQuest TP8 和 TP8+EP8 两组扫描共 20 个测点。TP8+SP+EP8 和 TP8+SP+EP8+DeepGEMM 各新增 10 个测点。各 IQuest 测点均验证了连续 36 步满批解码和完整图回放。 [MiMo 并发扫描原图](https://www.lmsys.org/images/blog/mimo-v2-flash/decode_1.png)

| 全机并发 | IQuest TP8 | IQuest TP8+EP8 | IQuest TP8+SP+EP8 | IQuest TP8+SP+EP8+DeepGEMM | MiMo DP2 / Attention TP4 / EP8 无 MTP |
| --- | ---: | ---: | ---: | ---: | ---: |
| 32 | 781 / 24.4 | 737 / 23.0 | 850 / 26.6 | 864 / 27.0 | 1,978 / 61.8 |
| 48 | 1,043 / 21.7 | 986 / 20.5 | 1,117 / 23.3 | 1,166 / 24.3 | 2,758 / 57.5 |
| 64 | 1,330 / 20.8 | 1,266 / 19.8 | 1,404 / 21.9 | 1,475 / 23.0 | 3,450 / 53.9 |
| 96 | 1,883 / 19.6 | 1,783 / 18.6 | 1,891 / 19.7 | 1,977 / 20.6 | 4,706 / 49.0 |
| 128 | **2,374 / 18.5** | **2,264 / 17.7** | 2,401 / 18.8 | 2,391 / 18.7 | **6,196 / 48.4** |

在五档并发上，IQuest 纯 TP8 的吞吐均比 TP8+EP8 高 **4.9%–5.9%**。影响更大的是执行方式。同一 16K、并发 32 的 EP8 测点，从 eager 的 **56.6** 提升到优化配置的 **728.8 token/s**，整套优化带来 **12.9 倍**提升。

### SP Decode 测量口径

IQuest TP8+SP+EP8 的 Decode 主表使用 6K Prefill 分块，H200 的动态 SP 门槛为每步 5,120 个调度 token。16K、并发 32 的优化测点共观测到 **85 步 SP forward**，五档并发下，稳态 Decode 每步只调度 32–128 个 token，低于 SP 门槛，全图回放走普通 TP8+EP8 路径。另用 16K 分块复测 eager 和图回放。16K 输入、并发 32 的 eager 结果为 **54.9 token/s**，相同显存预算的图回放测点为 **849.9 token/s**（15.5 倍）。同时复测了原 4K 分块的两组扫描，4K 调度上限低于动态 SP 门槛。首次 16K 分块扫描用 94% 的 GPU 显存预算，并发 128 时最多同时调度 106 个请求。两张 Decode 表采用 6K 分块、96.5% 显存预算重跑的完整扫描。

### DeepGEMM Decode 测量口径

DeepGEMM 的两组扫描默认使用 4,096 token 的 Prefill 调度上限和 96.1% GPU 显存预算。87 个 MoE 层在 Prefill 和稳态 Decode 均用 BF16 MegaMoE，包括小批 Decode 中的 SP。固定 16K 输入的扫描限定最大上下文为 17,408 token。固定并发 32 的扫描支持 66,560 token 上下文，捕获并发 32 的图。两组均保留批量稀疏注意力和分片 indexer。 并发 128 单独复测，使用 3,072 token 的 Prefill 调度上限和 96.5% GPU 显存预算，仅捕获并发 128 的图。

## Decode · 固定全机并发 32，增加输入长度

IQuest TP8 和 TP8+EP8 从 4K 拉到 64K 时，吞吐都只下降约 **1.5%**。64K 时，纯 TP8 仍有 **24.0 token/s/请求**，MiMo 为 **60.6**。MiMo 两张原图在 16K、并发 32 处分别给出 1,978 和 2,057，下表保留长度扫描原值。 [MiMo 长度扫描原图](https://www.lmsys.org/images/blog/mimo-v2-flash/decode_2.png)

### 整机输出吞吐（token/s）

| 输入长度 | IQuest TP8 | IQuest TP8+EP8 | IQuest TP8+SP+EP8 | IQuest TP8+SP+EP8+DeepGEMM | MiMo DP2 / Attention TP4 / EP8 无 MTP |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4K | 778 | 738 | 846 | 880 | 2,106 |
| 8K | 777 | 731 | 843 | 867 | 2,082 |
| 16K | 779 | 736 | 840 | 867 | 2,057 |
| 32K | 777 | 737 | 841 | 861 | 2,018 |
| 64K | 767 | 727 | 829 | 859 | 1,940 |

**完整生成 1K 输出**也单独跑了一次。IQuest TP8+EP8 在 16K 输入、并发 32 下实际返回 **32,768 个 token**，耗时 **79.97 秒**。含 prefill 的端到端吞吐为 **409.7 输出 token/s**，其中 898 个满批 decode 步的吞吐为 **735.7 token/s**，与短窗口测量一致。

**IQuest TP8+SP+EP8 完整生成 1K 输出。** 16K 输入、并发 32、16K Prefill 分块，实测返回 32,768 个 token，耗时 **56.90 秒**，含 Prefill 的端到端吞吐为 **575.9 输出 token/s**。898 个满批 Decode 步为 **847.6 token/s**，全请求共 32 步 SP forward。4K 分块的配套复测为 72.00 秒、455.1 端到端输出 token/s。

## Prefill · 4K–128K 的首 token 延迟与输入吞吐

四种 IQuest 配置均关闭前缀缓存，使用 16K Prefill 分块。首 token 延迟取单请求三次预热后测量的中位数，输入吞吐用并发 4 单独测量。MiMo 也关闭了前缀缓存，原图未披露 prefill 并发和并行配置，其输入吞吐曲线约为 **48–50 千 token/s**。 [MiMo prefill 原图](https://www.lmsys.org/images/blog/mimo-v2-flash/prefill.PNG)

### 首 token 延迟

| 输入 | IQuest TP8 | IQuest TP8+EP8 | IQuest TP8+SP+EP8 | IQuest TP8+SP+EP8+DeepGEMM | MiMo 并行配置未披露 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4K | 227 ms | 260 ms | 210 ms | 158 ms | 294 ms |
| 8K | 402 ms | 467 ms | 289 ms | 198 ms | 364 ms |
| 16K | **763 ms** | **887 ms** | 540 ms | 369 ms | **567 ms** |
| 32K | 1.56 s | 1.81 s | 1.08 s | 738 ms | 1.27 s |
| 64K | 3.23 s | 3.73 s | 2.18 s | 1.48 s | 2.77 s |
| 128K | **6.79 s** | **7.73 s** | 4.40 s | 3.02 s | **10.41 s** |

### 输入吞吐（token/s）

| 输入 | IQuest TP8 | IQuest TP8+EP8 | IQuest TP8+SP+EP8 | IQuest TP8+SP+EP8+DeepGEMM |
| --- | ---: | ---: | ---: | ---: |
| 4K | 22.1k | 18.8k | 27.5k | 38.2k |
| 8K | 21.8k | 18.7k | 29.4k | 42.1k |
| 16K | 21.5k | 18.4k | 30.4k | 44.5k |
| 32K | 20.9k | 18.0k | 30.2k | 44.5k |
| 64K | 20.2k | 17.6k | 30.0k | 44.0k |
| 128K | 19.3k | 16.9k | 29.8k | 43.4k |

**IQuest TP8+SP+EP8 的 8K 对照。** 使用 8×H200 运行完整 88 层 BF16 dummy 模型，DP1、单请求、8,192 token 单步 Prefill、输出 1 token。七轮无采集测量的最慢 rank 首 token 延迟中位数，关闭 SP 为 **383.66 ms**，开启 SP 为 **298.99 ms**，降低约 **22.1%**。该对照使用 eager 和 Triton experts，表中 TP8+SP+EP8 数据来自同口径的 16K 分块扫测。这次 8K 单步对照另外固定了 SP 开关，并保留七轮无采集测量。4K 单请求的 4,096 tokens 低于 SP 门槛，4K × 4 的吞吐测点则有 SP forward。

### IQuest TP8+SP+EP8+DeepGEMM · 8K 单步 Prefill

单步测试使用 8×H200、完整 88 层 BF16 dummy 模型、DP1、eager、单请求和冷前缀，单步调度 8,192 个输入 token 并返回首 token。7 轮无采集 TTFT 中位数为 **196.920 ms**，3 轮 Nsight Systems 采集时为 **200.240 ms**。上表采用独立长度扫测的结果，8K TTFT 为 **198.17 ms**。长度扫测另外测量了并发 4 的输入吞吐。

- 源仓库  [`shifangx/DeepGEMM`](https://github.com/shifangx/DeepGEMM)
- 实验分支  [`shifang/h200-bf16-megamoe`](https://github.com/shifangx/DeepGEMM/tree/shifang/h200-bf16-megamoe)
- Commit  [`c4fff681773702083839d6573b8d0b6a4532aa5d`](https://github.com/shifangx/DeepGEMM/commit/c4fff681773702083839d6573b8d0b6a4532aa5d)
- [BF16 latent fusion 入口](https://github.com/shifangx/DeepGEMM/blob/c4fff681773702083839d6573b8d0b6a4532aa5d/deep_gemm/mega/bf16_latent.py#L60) ·  [Hopper BF16 MegaMoE C++ 入口](https://github.com/shifangx/DeepGEMM/blob/c4fff681773702083839d6573b8d0b6a4532aa5d/csrc/apis/sm90_mega.hpp#L292)

[DeepGEMM Forward 分析](8k_prefill_forward_analysis_tp8_sp_ep8_deepgemm.md)

原扫描中，IQuest 纯 TP8 在全部六个长度上的 prefill 都快于 TP8+EP8。与 MiMo 原图相比，IQuest 在 8K–64K 的首 token 更慢，到 128K 时纯 TP8 的首 token 延迟低约 **35%**。分块大小也会改变这个比较：仅把 IQuest 的分块从 4K 调至 16K，16K 输入的纯 TP8 首 token 就从 **916 ms** 降到 **763 ms**。

## 为什么没有 TP1+CP4 测点

**当前 IQuest‑M2 的 vLLM 实现无法启动这组配置进入计时。** vLLM 分别配置 Prefill 和 Decode 的上下文并行，TP1 下两种配置都受限。

- **Prefill CP4（PCP4）**。IQuest‑M2 的稀疏注意力层使用 `ISAImpl`，其 `supports_pcp` 为 `False`。配置 `--prefill-context-parallel-size 4` 时，vLLM 在初始化 Attention 后端时会检查每层是否支持 PCP。ISA 层无法通过，因而不会进入 Prefill 计时。
- **Decode CP4（DCP4）**。DCP 复用 TP 组内的 GPU，要求 TP 大小能被 DCP 大小整除。`TP=1` 与 `--decode-context-parallel-size 4` 会在配置校验时被拒绝。

**四卡 BF16 容量也不足。** 若使用 TP1 + PCP4、DP1、PP1，则总共四张卡。按本页 87 个 MoE 层、每层 512 个专家及三个 1536×1536 BF16 权重矩阵计算，仅 routed expert 权重合计 587.25 GiB。即使均摊到四卡，每卡也需要 146.81 GiB，已超过H200 的每卡约 140.4 GiB。该估算还未计入其余模型权重和 KV cache。 [模型配置](../model/config.json)

## 开启 SP 后，TP rank 还有重复计算吗？

以 IQuest‑M2 的 TP8/SP 单步 8K Prefill 为例，SP 把 Decoder 的残差流按 token 切分。Attention 仍按 head 切分，部分算子在 AllGather 后会重复处理相同的 token。

- **按 token 切分。** 每个 rank 对不同的 1,024 个 token 执行层内残差流 RMSNorm、残差加法和 MoE 路由。共享专家在各 rank 持有相同权重，处理的 token 各不相同。
- **按 head 切分。** Attention 前通过 AllGather 收齐 8,192 个 token。每个 rank 使用完整序列计算自己的 6 个 Q heads 和 1 个 KV head，输出投影后通过 ReduceScatter 恢复 token 分片。
- **仍会重复的计算。** ISA indexer 的输入投影在 TP rank 间复制，仍对相同 token 计算。启用 indexer 分片且命中分片路径时，选块打分可以按 query 分摊。最后一个 Decoder layer 结束后，各 rank 先 AllGather 再各自执行 Final RMSNorm，这一层归一化仍然重复。

## MTP

IQuest 的原生单层 MTP 在 dummy 权重下实际接受 **0/1,152** 个候选，eager 吞吐为 **50.6 token/s**。真实 MTP 收益需要用训练后的权重测量。MiMo 的三层 MTP 在平均接受长度 3.6 时，同点达到 **4,839 token/s**。 [MiMo MTP 原图](https://www.lmsys.org/images/blog/mimo-v2-flash/decode_1.png)

IQuest TP8+SP+EP8 在 16K 分块、16K 输入、并发 32 的原生单层 MTP eager 复测中接受 **0/1,152** 个候选，吞吐为 **48.6 token/s**。4K 分块复测接受 0/1,152 个候选，吞吐为 42.9 token/s。
