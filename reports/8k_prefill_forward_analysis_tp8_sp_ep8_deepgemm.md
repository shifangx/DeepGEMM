# IQuest-M2 8K Prefill · TP8+SP+EP8 · DeepGEMM BF16 MegaMoE

Forward 耗时分析 · 8×H200 · 8,192 token · BF16 权重与激活 · 融合 latent/shared 前后投影

## TP8+SP+EP8 耗时概览

DP1、eager、冷前缀，每步处理一个 8,192 token 请求并返回首 token。SP 每卡处理 1,024 个输入 token。

| 指标 | ms |
| --- | --- |
| 首 token 延迟 · 无采集中位数 | 196.920 |
| 首 token 延迟 · 采集中位数 | 200.240 |
| Worker step kernel 累计 · 8 卡均值 | 181.723 |
| Worker step kernel 区间并集 · 8 卡均值 | 181.658 |
| 模型 Forward kernel 累计 · 8 卡均值 | 181.650 |
| 模型 Forward kernel 累计 · 逻辑 GPU 0 | 181.615 |
| Routed MegaMoE L1/L2 · 8 卡均值 | 67.846 |

## 模型整体 Forward

模型 Forward 统计 Embedding 至 Final RMSNorm 的 kernel。LM head 在下方单列。按 CUDA launch 的 NVTX 范围、卡和采集轮次统计。

- **Embedding** · 1.432 ms
- **88 层 Decoder** · 179.605 ms
- **Final RMSNorm** · 0.235 ms
- **LM head** · 0.065 ms

| 设备 | CUDA stream | Kernel 数/步 | 累计 ms | 跨度 ms | 独立通信 ms |
| --- | --- | --- | --- | --- | --- |
| GPU 0 | 1 | 5605.00 | 181.615 | 193.864 | 29.205 |
| GPU 1 | 1 | 5605.00 | 181.205 | 193.840 | 28.688 |
| GPU 2 | 1 | 5605.00 | 181.973 | 194.039 | 29.242 |
| GPU 3 | 1 | 5605.00 | 181.834 | 193.936 | 29.231 |
| GPU 4 | 1 | 5605.00 | 181.991 | 194.083 | 29.335 |
| GPU 5 | 1 | 5605.00 | 180.863 | 193.917 | 28.758 |
| GPU 6 | 1 | 5605.00 | 181.845 | 194.010 | 29.263 |
| GPU 7 | 1 | 5605.00 | 181.870 | 193.900 | 29.335 |

**模型边界**

| 阶段 | Kernel 数/卡/步 | 累计 ms/卡/步 |
| --- | --- | --- |
| Embedding | 14.00 | 1.432 |
| Final RMSNorm | 7.00 | 0.235 |
| LM head | 6.00 | 0.065 |

累计是 kernel duration 之和。跨度是单卡首个 kernel 到末个 kernel。MegaMoE 内部的 NVLink dispatch/combine 已计入 L1/L2 耗时。

### 整网 Attention 与 MoE 耗时占 E2E 比例

| 精度 | E2E TTFT（ms） | Attention（ms/卡/步） | Attention / E2E | MoE（ms/卡/步） | MoE / E2E |
| --- | --- | --- | --- | --- | --- |
| BF16 | 200.240 | 87.834 | 43.86% | 80.672 | 40.29% |

按 CUDA launch 的 NVTX 归属累计 kernel duration，对 8 卡 × 3 个采集步取平均。E2E 取同一批采集轮次的最慢 rank 首 token 延迟中位数。该比例反映平均单卡 kernel 累计相对端到端耗时的量级，可能包含 GPU 工作重叠。

Attention 覆盖 88 层，包含 Attention 分支内的投影、索引、TP AllGather 和输出 ReduceScatter。MoE 覆盖 87 层，包含 Router、routed/shared 分支、前后投影及其通信。首层 Dense FFN、层间 RMSNorm、Embedding 和 LM head 均在这两项之外。

## 88 层 Decoder

分段列、调用数和有效算力采用逻辑 GPU 0 的三轮均值。8 卡均值列对 24 个卡×轮样本做平均。单元格中的时间均为毫秒。88 层在 8 卡上的平均累计时间为 **179.605 ms**，对应估算 33.1294 TFLOP/卡/步。

| 层 | 路径 | Attention | 层内边界 | Dense | MoE | 累计 ms | 8 卡均值 ms | Kernel/步 | 模型 TFLOP/卡 | 有效 TFLOP/s/卡 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L00 | ISA + Dense | 2.303 | 0.193 | 0.686 | 0.000 | 3.181 | 3.229 | 85.0 | 0.4448 | 139.8 |
| L01 | SWA + MoE | 0.665 | 0.117 | 0.000 | 0.934 | 1.716 | 1.718 | 61.0 | 0.3574 | 208.2 |
| L02 | SWA + MoE | 0.663 | 0.117 | 0.000 | 0.918 | 1.698 | 1.695 | 61.0 | 0.3574 | 210.5 |
| L03 | SWA + MoE | 0.661 | 0.118 | 0.000 | 0.960 | 1.738 | 1.731 | 61.0 | 0.3574 | 205.6 |
| L04 | ISA 计算选块 + MoE | 2.280 | 0.117 | 0.000 | 0.921 | 3.318 | 3.306 | 77.0 | 0.4673 | 140.9 |
| L05 | SWA + MoE | 0.666 | 0.117 | 0.000 | 0.926 | 1.709 | 1.707 | 61.0 | 0.3574 | 209.1 |
| L06 | SWA + MoE | 0.665 | 0.117 | 0.000 | 0.912 | 1.693 | 1.691 | 61.0 | 0.3574 | 211.1 |
| L07 | SWA + MoE | 0.661 | 0.118 | 0.000 | 0.928 | 1.707 | 1.707 | 61.0 | 0.3574 | 209.4 |
| L08 | ISA 复用选块 + MoE | 1.678 | 0.117 | 0.000 | 0.918 | 2.713 | 2.711 | 62.0 | 0.3922 | 144.5 |
| L09 | SWA + MoE | 0.662 | 0.117 | 0.000 | 0.956 | 1.736 | 1.732 | 61.0 | 0.3574 | 205.9 |
| L10 | SWA + MoE | 0.668 | 0.117 | 0.000 | 0.915 | 1.700 | 1.696 | 61.0 | 0.3574 | 210.2 |
| L11 | SWA + MoE | 0.667 | 0.117 | 0.000 | 0.934 | 1.719 | 1.717 | 61.0 | 0.3574 | 208.0 |
| L12 | ISA 计算选块 + MoE | 2.184 | 0.118 | 0.000 | 0.915 | 3.216 | 3.213 | 77.0 | 0.4673 | 145.3 |
| L13 | SWA + MoE | 0.658 | 0.117 | 0.000 | 0.946 | 1.722 | 1.723 | 61.0 | 0.3574 | 207.6 |
| L14 | SWA + MoE | 0.660 | 0.117 | 0.000 | 0.926 | 1.703 | 1.702 | 61.0 | 0.3574 | 209.8 |
| L15 | SWA + MoE | 0.661 | 0.118 | 0.000 | 0.939 | 1.718 | 1.716 | 61.0 | 0.3574 | 208.0 |
| L16 | ISA 复用选块 + MoE | 1.681 | 0.117 | 0.000 | 0.909 | 2.707 | 2.706 | 62.0 | 0.3922 | 144.9 |
| L17 | SWA + MoE | 0.660 | 0.118 | 0.000 | 0.932 | 1.710 | 1.709 | 61.0 | 0.3574 | 209.0 |
| L18 | SWA + MoE | 0.659 | 0.117 | 0.000 | 0.912 | 1.688 | 1.688 | 61.0 | 0.3574 | 211.7 |
| L19 | SWA + MoE | 0.665 | 0.117 | 0.000 | 0.931 | 1.713 | 1.710 | 61.0 | 0.3574 | 208.7 |
| L20 | ISA 计算选块 + MoE | 2.185 | 0.117 | 0.000 | 0.917 | 3.219 | 3.218 | 77.0 | 0.4673 | 145.2 |
| L21 | SWA + MoE | 0.660 | 0.117 | 0.000 | 0.931 | 1.708 | 1.706 | 61.0 | 0.3574 | 209.3 |
| L22 | SWA + MoE | 0.660 | 0.117 | 0.000 | 0.924 | 1.701 | 1.701 | 61.0 | 0.3574 | 210.1 |
| L23 | SWA + MoE | 0.659 | 0.117 | 0.000 | 0.926 | 1.703 | 1.702 | 61.0 | 0.3574 | 209.9 |
| L24 | ISA 复用选块 + MoE | 1.677 | 0.118 | 0.000 | 0.921 | 2.716 | 2.714 | 62.0 | 0.3922 | 144.4 |
| L25 | SWA + MoE | 0.658 | 0.117 | 0.000 | 0.928 | 1.703 | 1.703 | 61.0 | 0.3574 | 209.9 |
| L26 | SWA + MoE | 0.662 | 0.118 | 0.000 | 0.914 | 1.694 | 1.694 | 61.0 | 0.3574 | 210.9 |
| L27 | SWA + MoE | 0.659 | 0.117 | 0.000 | 0.930 | 1.706 | 1.705 | 61.0 | 0.3574 | 209.5 |
| L28 | ISA 计算选块 + MoE | 2.180 | 0.117 | 0.000 | 0.922 | 3.219 | 3.218 | 77.0 | 0.4673 | 145.2 |
| L29 | SWA + MoE | 0.659 | 0.117 | 0.000 | 0.935 | 1.710 | 1.711 | 61.0 | 0.3574 | 208.9 |
| L30 | SWA + MoE | 0.658 | 0.117 | 0.000 | 0.918 | 1.693 | 1.693 | 61.0 | 0.3574 | 211.1 |
| L31 | SWA + MoE | 0.661 | 0.117 | 0.000 | 0.942 | 1.721 | 1.720 | 61.0 | 0.3574 | 207.7 |
| L32 | ISA 复用选块 + MoE | 1.680 | 0.117 | 0.000 | 0.918 | 2.716 | 2.715 | 62.0 | 0.3922 | 144.4 |
| L33 | SWA + MoE | 0.658 | 0.117 | 0.000 | 0.935 | 1.710 | 1.709 | 61.0 | 0.3574 | 209.0 |
| L34 | SWA + MoE | 0.658 | 0.117 | 0.000 | 0.923 | 1.699 | 1.698 | 61.0 | 0.3574 | 210.4 |
| L35 | SWA + MoE | 0.662 | 0.117 | 0.000 | 0.933 | 1.712 | 1.712 | 61.0 | 0.3574 | 208.7 |
| L36 | ISA 计算选块 + MoE | 2.177 | 0.117 | 0.000 | 0.928 | 3.222 | 3.223 | 77.0 | 0.4673 | 145.1 |
| L37 | SWA + MoE | 0.661 | 0.117 | 0.000 | 0.926 | 1.703 | 1.701 | 61.0 | 0.3574 | 209.8 |
| L38 | SWA + MoE | 0.661 | 0.117 | 0.000 | 0.922 | 1.701 | 1.700 | 61.0 | 0.3574 | 210.1 |
| L39 | SWA + MoE | 0.660 | 0.118 | 0.000 | 0.935 | 1.713 | 1.711 | 61.0 | 0.3574 | 208.7 |
| L40 | ISA 复用选块 + MoE | 1.676 | 0.116 | 0.000 | 0.929 | 2.721 | 2.721 | 62.0 | 0.3922 | 144.1 |
| L41 | SWA + MoE | 0.660 | 0.117 | 0.000 | 0.927 | 1.704 | 1.703 | 61.0 | 0.3574 | 209.7 |
| L42 | SWA + MoE | 0.660 | 0.117 | 0.000 | 0.938 | 1.715 | 1.714 | 61.0 | 0.3574 | 208.4 |
| L43 | SWA + MoE | 0.660 | 0.117 | 0.000 | 0.929 | 1.706 | 1.705 | 61.0 | 0.3574 | 209.5 |
| L44 | ISA 计算选块 + MoE | 2.178 | 0.117 | 0.000 | 0.927 | 3.222 | 3.219 | 77.0 | 0.4673 | 145.1 |
| L45 | SWA + MoE | 0.659 | 0.117 | 0.000 | 0.936 | 1.712 | 1.712 | 61.0 | 0.3574 | 208.8 |
| L46 | SWA + MoE | 0.660 | 0.117 | 0.000 | 0.929 | 1.706 | 1.706 | 61.0 | 0.3574 | 209.4 |
| L47 | SWA + MoE | 0.659 | 0.117 | 0.000 | 0.938 | 1.714 | 1.715 | 61.0 | 0.3574 | 208.5 |
| L48 | ISA 复用选块 + MoE | 1.676 | 0.117 | 0.000 | 0.933 | 2.726 | 2.726 | 62.0 | 0.3922 | 143.8 |
| L49 | SWA + MoE | 0.659 | 0.118 | 0.000 | 0.935 | 1.712 | 1.712 | 61.0 | 0.3574 | 208.8 |
| L50 | SWA + MoE | 0.658 | 0.117 | 0.000 | 0.936 | 1.711 | 1.710 | 61.0 | 0.3574 | 208.9 |
| L51 | SWA + MoE | 0.660 | 0.117 | 0.000 | 0.937 | 1.715 | 1.711 | 61.0 | 0.3574 | 208.4 |
| L52 | ISA 计算选块 + MoE | 2.180 | 0.117 | 0.000 | 0.930 | 3.227 | 3.227 | 77.0 | 0.4673 | 144.8 |
| L53 | SWA + MoE | 0.662 | 0.117 | 0.000 | 0.934 | 1.714 | 1.712 | 61.0 | 0.3574 | 208.5 |
| L54 | SWA + MoE | 0.661 | 0.118 | 0.000 | 0.928 | 1.706 | 1.705 | 61.0 | 0.3574 | 209.4 |
| L55 | SWA + MoE | 0.661 | 0.116 | 0.000 | 0.932 | 1.710 | 1.709 | 61.0 | 0.3574 | 209.0 |
| L56 | ISA 复用选块 + MoE | 1.680 | 0.117 | 0.000 | 0.934 | 2.731 | 2.730 | 62.0 | 0.3922 | 143.6 |
| L57 | SWA + MoE | 0.660 | 0.117 | 0.000 | 0.945 | 1.723 | 1.722 | 61.0 | 0.3574 | 207.5 |
| L58 | SWA + MoE | 0.662 | 0.117 | 0.000 | 0.934 | 1.712 | 1.710 | 61.0 | 0.3574 | 208.7 |
| L59 | SWA + MoE | 0.659 | 0.117 | 0.000 | 0.939 | 1.715 | 1.715 | 61.0 | 0.3574 | 208.4 |
| L60 | ISA 计算选块 + MoE | 2.180 | 0.117 | 0.000 | 0.934 | 3.231 | 3.231 | 77.0 | 0.4673 | 144.7 |
| L61 | SWA + MoE | 0.660 | 0.117 | 0.000 | 0.947 | 1.724 | 1.723 | 61.0 | 0.3574 | 207.3 |
| L62 | SWA + MoE | 0.660 | 0.117 | 0.000 | 0.933 | 1.710 | 1.708 | 61.0 | 0.3574 | 209.0 |
| L63 | SWA + MoE | 0.659 | 0.118 | 0.000 | 0.938 | 1.714 | 1.716 | 61.0 | 0.3574 | 208.5 |
| L64 | ISA 复用选块 + MoE | 1.677 | 0.118 | 0.000 | 0.923 | 2.718 | 2.717 | 62.0 | 0.3922 | 144.3 |
| L65 | SWA + MoE | 0.658 | 0.117 | 0.000 | 0.944 | 1.720 | 1.721 | 61.0 | 0.3574 | 207.8 |
| L66 | SWA + MoE | 0.659 | 0.118 | 0.000 | 0.926 | 1.703 | 1.703 | 61.0 | 0.3574 | 209.8 |
| L67 | SWA + MoE | 0.660 | 0.118 | 0.000 | 0.935 | 1.713 | 1.711 | 61.0 | 0.3574 | 208.6 |
| L68 | ISA 计算选块 + MoE | 2.175 | 0.117 | 0.000 | 0.925 | 3.216 | 3.218 | 77.0 | 0.4673 | 145.3 |
| L69 | SWA + MoE | 0.661 | 0.117 | 0.000 | 0.923 | 1.701 | 1.699 | 61.0 | 0.3574 | 210.1 |
| L70 | SWA + MoE | 0.662 | 0.118 | 0.000 | 0.929 | 1.708 | 1.706 | 61.0 | 0.3574 | 209.2 |
| L71 | SWA + MoE | 0.661 | 0.117 | 0.000 | 0.919 | 1.698 | 1.695 | 61.0 | 0.3574 | 210.5 |
| L72 | ISA 复用选块 + MoE | 1.677 | 0.117 | 0.000 | 0.918 | 2.712 | 2.711 | 62.0 | 0.3922 | 144.6 |
| L73 | SWA + MoE | 0.661 | 0.117 | 0.000 | 0.929 | 1.707 | 1.707 | 61.0 | 0.3574 | 209.4 |
| L74 | SWA + MoE | 0.661 | 0.118 | 0.000 | 0.929 | 1.708 | 1.706 | 61.0 | 0.3574 | 209.3 |
| L75 | SWA + MoE | 0.659 | 0.117 | 0.000 | 0.923 | 1.699 | 1.697 | 61.0 | 0.3574 | 210.3 |
| L76 | ISA 计算选块 + MoE | 2.177 | 0.118 | 0.000 | 0.924 | 3.219 | 3.218 | 77.0 | 0.4673 | 145.2 |
| L77 | SWA + MoE | 0.661 | 0.118 | 0.000 | 0.918 | 1.697 | 1.697 | 61.0 | 0.3574 | 210.6 |
| L78 | SWA + MoE | 0.658 | 0.118 | 0.000 | 0.925 | 1.701 | 1.701 | 61.0 | 0.3574 | 210.1 |
| L79 | SWA + MoE | 0.663 | 0.117 | 0.000 | 0.924 | 1.704 | 1.702 | 61.0 | 0.3574 | 209.8 |
| L80 | ISA 复用选块 + MoE | 1.678 | 0.117 | 0.000 | 0.928 | 2.723 | 2.721 | 62.0 | 0.3922 | 144.0 |
| L81 | SWA + MoE | 0.662 | 0.117 | 0.000 | 0.920 | 1.699 | 1.699 | 61.0 | 0.3574 | 210.3 |
| L82 | SWA + MoE | 0.658 | 0.117 | 0.000 | 0.929 | 1.704 | 1.702 | 61.0 | 0.3574 | 209.7 |
| L83 | SWA + MoE | 0.660 | 0.117 | 0.000 | 0.927 | 1.704 | 1.704 | 61.0 | 0.3574 | 209.7 |
| L84 | ISA 计算选块 + MoE | 2.181 | 0.117 | 0.000 | 0.923 | 3.221 | 3.219 | 77.0 | 0.4673 | 145.1 |
| L85 | SWA + MoE | 0.661 | 0.117 | 0.000 | 0.928 | 1.705 | 1.705 | 61.0 | 0.3574 | 209.6 |
| L86 | SWA + MoE | 0.660 | 0.117 | 0.000 | 0.926 | 1.703 | 1.703 | 61.0 | 0.3574 | 209.9 |
| L87 | ISA 复用选块 + MoE | 1.675 | 0.117 | 0.000 | 0.929 | 2.721 | 2.720 | 62.0 | 0.3922 | 144.1 |

## 层内模块 Forward

四个代表层分别展示首层稠密 FFN、滑窗注意力、ISA 计算选块与 ISA 复用选块。模块 Kernel 累计按 **8 卡 × 3 轮** 归一化。

### L00 · ISA + Dense

该层 kernel 累计 **3.229 ms/卡/步**，有效 137.8 TFLOP/s/卡。

- **输入 RMSNorm** · 0.039 ms
- **Attention** · 2.346 ms
- **Attention 后 RMSNorm** · 0.045 ms
- **FFN 前 RMSNorm** · 0.036 ms
- **Dense FFN** · 0.690 ms
- **FFN 后 RMSNorm** · 0.045 ms

#### 输入 RMSNorm · 0.039 ms

| Kernel | 调用/卡/步 | 累计 ms/卡/步 |
| --- | --- | --- |
| `elementwise_kernel` · `void at::native::elementwise_kernel<(int)128, (int)2, void at::native::gpu_kernel_impl_nocast<at::native::BinaryFunctor<float, float, float, at::native::binary_internal::MulFunctor<float>>>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3)` · grid 12,288 × 1 × 1 · block 128 × 1 × 1 | 2.00 | 0.018 |
| `reduce_kernel` · `void at::native::reduce_kernel<(int)512, (int)1, at::native::ReduceOp<float, at::native::MeanOps<float, float, float, float>, unsigned int, float, (int)4, (int)4>>(T3)` · grid 64 × 1 × 1 · block 32 × 16 × 1 | 1.00 | 0.008 |
| `vectorized_elementwise_kernel` · `void at::native::vectorized_elementwise_kernel<(int)4, void at::native::<unnamed>::pow_tensor_scalar_kernel_impl<float, float>(at::TensorIteratorBase &, T2)::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>>(int, T2, T3)` · grid 3,072 × 1 × 1 · block 128 × 1 × 1 | 1.00 | 0.007 |
| `unrolled_elementwise_kernel` · `void at::native::unrolled_elementwise_kernel<at::native::direct_copy_kernel_cuda(at::TensorIteratorBase &)::[lambda() (instance 3)]::operator ()() const::[lambda() (instance 7)]::operator ()() const::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>, (int)4, TrivialOffsetCalculator<(int)1, unsigned int>, TrivialOffsetCalculator<(int)1, unsigned int>, at::native::memory::LoadWithCast<(int)1>, at::native::memory::StoreWithCast<(int)1>>(int, T1, T2, T4, T5, T6, T7)` · grid 6 × 1 × 1 · block 128 × 1 × 1 | 1.00 | 0.003 |
| `vectorized_elementwise_kernel` · `void at::native::vectorized_elementwise_kernel<(int)4, at::native::CUDAFunctorOnSelf_add<float>, std::array<char *, (unsigned long)2>>(int, T2, T3)` · grid 1 × 1 × 1 · block 128 × 1 × 1 | 1.00 | 0.001 |
| `vectorized_elementwise_kernel` · `void at::native::vectorized_elementwise_kernel<(int)4, at::native::rsqrt_kernel_cuda(at::TensorIteratorBase &)::[lambda() (instance 2)]::operator ()() const::[lambda() (instance 2)]::operator ()() const::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>>(int, T2, T3)` · grid 1 × 1 × 1 · block 128 × 1 × 1 | 1.00 | 0.001 |

#### Attention · 2.346 ms

| Kernel | 调用/卡/步 | 累计 ms/卡/步 |
| --- | --- | --- |
| `sparse_gqa_paged_packed_partial_sm90_kernel` · grid 8,192 × 1 × 1 · block 384 × 1 × 1 | 1.00 | 1.041 |
| `ncclDevKernel_ReduceScatter_Sum_bf16_RING_LL` · `ncclDevKernel_ReduceScatter_Sum_bf16_RING_LL(ncclDevKernelArgsStorage<(unsigned long)4096>)` · grid 24 × 1 × 1 · block 544 × 1 × 1 | 1.00 | 0.414 |
| `ncclDevKernel_AllGather_RING_LL` · `ncclDevKernel_AllGather_RING_LL(ncclDevKernelArgsStorage<(unsigned long)4096>)` · grid 24 × 1 × 1 · block 544 × 1 × 1 | 1.00 | 0.158 |
| `nvjet_tst_192x192_64x4_1x2_h_bz_coopB_TNN` · grid 2 × 66 × 1 · block 384 × 1 × 1 | 1.00 | 0.151 |
| `score_mean_prefill` · `void ubiq::isa::<unnamed>::score_mean_prefill<(int)8, (int)4, (int)128, (bool)0>(const __nv_bfloat16 *, const __nv_bfloat16 *, const __nv_bfloat16 *, const int *, float *, int, int, int, int, int, int, int, int, float, bool, const int *, int, int, const int *, int, int *, int)` · grid 2 × 1 × 512 · block 128 × 1 × 1 | 1.00 | 0.130 |
| `select_register_kernel` · `void ubiq::deepselect::detail::select_register_kernel<(int)8, (int)256, (int)544, (bool)0, (int)4, (bool)0, (bool)0>(const float *, const int *, int *, int *, int, long, int, int, const int *, float *, int, const int *, int, unsigned int *, int)` · grid 8,192 × 1 × 1 · block 256 × 1 × 1 | 1.00 | 0.068 |
| `nvjet_tst_256x128_64x4_1x2_h_bz_coopA_TNT` · grid 2 × 66 × 1 · block 384 × 1 × 1 | 1.00 | 0.055 |
| `vectorized_layer_norm_kernel` · `void at::native::<unnamed>::vectorized_layer_norm_kernel<c10::BFloat16, float, (bool)1>(int, T2, const T1 *, const T1 *, const T1 *, T2 *, T2 *, T1 *)` · grid 65,536 × 1 × 1 · block 32 × 4 × 1 | 1.00 | 0.042 |
| `_indexer_norm_rope` · grid 8,192 × 8 × 1 · block 128 × 1 × 1 | 1.00 | 0.041 |
| `elementwise_kernel` · `void at::native::elementwise_kernel<(int)128, (int)2, void at::native::gpu_kernel_impl_nocast<at::native::BinaryFunctor<float, float, float, at::native::binary_internal::MulFunctor<float>>>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3)` · grid 24,576 × 1 × 1 · block 128 × 1 × 1 | 2.00 | 0.039 |
| `_apply_sink_key_kernel` · grid 12,288 × 1 × 1 · block 128 × 1 × 1 | 1.00 | 0.030 |
| `elementwise_kernel` · `void at::native::elementwise_kernel<(int)128, (int)4, void at::native::gpu_kernel_impl<at::native::direct_copy_kernel_cuda(at::TensorIteratorBase &)::[lambda() (instance 3)]::operator ()() const::[lambda() (instance 7)]::operator ()() const::[lambda(float) (instance 1)]>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3)` · grid 12,288 × 1 × 1 · block 128 × 1 × 1 | 1.00 | 0.023 |
| `elementwise_kernel` · `void at::native::elementwise_kernel<(int)128, (int)4, void at::native::gpu_kernel_impl_nocast<at::native::direct_copy_kernel_cuda(at::TensorIteratorBase &)::[lambda() (instance 3)]::operator ()() const::[lambda() (instance 12)]::operator ()() const::[lambda(c10::BFloat16) (instance 1)]>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3)` · grid 16,384 × 1 × 1 · block 128 × 1 × 1 | 1.00 | 0.022 |
| `elementwise_kernel` · `void at::native::elementwise_kernel<(int)128, (int)4, void at::native::gpu_kernel_impl_nocast<at::native::<unnamed>::where_kernel_impl(at::TensorIterator &)::[lambda() (instance 1)]::operator ()() const::[lambda() (instance 3)]::operator ()() const::[lambda(bool, c10::BFloat16, c10::BFloat16) (instance 1)]>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3)` · grid 12,288 × 1 × 1 · block 128 × 1 × 1 | 1.00 | 0.016 |
| `reduce_kernel` · `void at::native::reduce_kernel<(int)512, (int)1, at::native::ReduceOp<float, at::native::MeanOps<float, float, float, float>, unsigned int, float, (int)4, (int)4>>(T3)` · grid 3,072 × 1 × 1 · block 32 × 16 × 1 | 1.00 | 0.014 |
| `reshape_and_cache_flash_kernel` · `void vllm::reshape_and_cache_flash_kernel<__nv_bfloat16, __nv_bfloat16, (vllm::Fp8KVCacheDataType)0>(const T1 *, const T1 *, T2 *, T2 *, const long *, long, long, long, long, long, int, int, int, const float *, const float *, int)` · grid 8,192 × 1 × 1 · block 128 × 1 × 1 | 1.00 | 0.012 |

#### Attention 后 RMSNorm · 0.045 ms

| Kernel | 调用/卡/步 | 累计 ms/卡/步 |
| --- | --- | --- |
| `elementwise_kernel` · `void at::native::elementwise_kernel<(int)128, (int)2, void at::native::gpu_kernel_impl_nocast<at::native::BinaryFunctor<float, float, float, at::native::binary_internal::MulFunctor<float>>>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3)` · grid 12,288 × 1 × 1 · block 128 × 1 × 1 | 2.00 | 0.018 |
| `unrolled_elementwise_kernel` · `void at::native::unrolled_elementwise_kernel<at::native::direct_copy_kernel_cuda(at::TensorIteratorBase &)::[lambda() (instance 3)]::operator ()() const::[lambda() (instance 7)]::operator ()() const::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>, (int)4, TrivialOffsetCalculator<(int)1, unsigned int>, TrivialOffsetCalculator<(int)1, unsigned int>, at::native::memory::LoadWithCast<(int)1>, at::native::memory::StoreWithCast<(int)1>>(int, T1, T2, T4, T5, T6, T7)` · grid 6,144 × 1 × 1 · block 128 × 1 × 1 | 1.00 | 0.008 |
| `reduce_kernel` · `void at::native::reduce_kernel<(int)512, (int)1, at::native::ReduceOp<float, at::native::MeanOps<float, float, float, float>, unsigned int, float, (int)4, (int)4>>(T3)` · grid 64 × 1 × 1 · block 32 × 16 × 1 | 1.00 | 0.008 |
| `vectorized_elementwise_kernel` · `void at::native::vectorized_elementwise_kernel<(int)4, void at::native::<unnamed>::pow_tensor_scalar_kernel_impl<float, float>(at::TensorIteratorBase &, T2)::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>>(int, T2, T3)` · grid 3,072 × 1 × 1 · block 128 × 1 × 1 | 1.00 | 0.005 |
| `unrolled_elementwise_kernel` · `void at::native::unrolled_elementwise_kernel<at::native::direct_copy_kernel_cuda(at::TensorIteratorBase &)::[lambda() (instance 3)]::operator ()() const::[lambda() (instance 7)]::operator ()() const::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>, (int)4, TrivialOffsetCalculator<(int)1, unsigned int>, TrivialOffsetCalculator<(int)1, unsigned int>, at::native::memory::LoadWithCast<(int)1>, at::native::memory::StoreWithCast<(int)1>>(int, T1, T2, T4, T5, T6, T7)` · grid 6 × 1 × 1 · block 128 × 1 × 1 | 1.00 | 0.003 |
| `vectorized_elementwise_kernel` · `void at::native::vectorized_elementwise_kernel<(int)4, at::native::CUDAFunctorOnSelf_add<float>, std::array<char *, (unsigned long)2>>(int, T2, T3)` · grid 1 × 1 × 1 · block 128 × 1 × 1 | 1.00 | 0.001 |
| `vectorized_elementwise_kernel` · `void at::native::vectorized_elementwise_kernel<(int)4, at::native::rsqrt_kernel_cuda(at::TensorIteratorBase &)::[lambda() (instance 2)]::operator ()() const::[lambda() (instance 2)]::operator ()() const::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>>(int, T2, T3)` · grid 1 × 1 × 1 · block 128 × 1 × 1 | 1.00 | 0.001 |

#### FFN 前 RMSNorm · 0.036 ms

| Kernel | 调用/卡/步 | 累计 ms/卡/步 |
| --- | --- | --- |
| `elementwise_kernel` · `void at::native::elementwise_kernel<(int)128, (int)2, void at::native::gpu_kernel_impl_nocast<at::native::BinaryFunctor<float, float, float, at::native::binary_internal::MulFunctor<float>>>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3)` · grid 12,288 × 1 × 1 · block 128 × 1 × 1 | 2.00 | 0.018 |
| `reduce_kernel` · `void at::native::reduce_kernel<(int)512, (int)1, at::native::ReduceOp<float, at::native::MeanOps<float, float, float, float>, unsigned int, float, (int)4, (int)4>>(T3)` · grid 64 × 1 × 1 · block 32 × 16 × 1 | 1.00 | 0.008 |
| `vectorized_elementwise_kernel` · `void at::native::vectorized_elementwise_kernel<(int)4, void at::native::<unnamed>::pow_tensor_scalar_kernel_impl<float, float>(at::TensorIteratorBase &, T2)::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>>(int, T2, T3)` · grid 3,072 × 1 × 1 · block 128 × 1 × 1 | 1.00 | 0.005 |
| `unrolled_elementwise_kernel` · `void at::native::unrolled_elementwise_kernel<at::native::direct_copy_kernel_cuda(at::TensorIteratorBase &)::[lambda() (instance 3)]::operator ()() const::[lambda() (instance 7)]::operator ()() const::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>, (int)4, TrivialOffsetCalculator<(int)1, unsigned int>, TrivialOffsetCalculator<(int)1, unsigned int>, at::native::memory::LoadWithCast<(int)1>, at::native::memory::StoreWithCast<(int)1>>(int, T1, T2, T4, T5, T6, T7)` · grid 6 × 1 × 1 · block 128 × 1 × 1 | 1.00 | 0.003 |
| `vectorized_elementwise_kernel` · `void at::native::vectorized_elementwise_kernel<(int)4, at::native::CUDAFunctorOnSelf_add<float>, std::array<char *, (unsigned long)2>>(int, T2, T3)` · grid 1 × 1 × 1 · block 128 × 1 × 1 | 1.00 | 0.001 |
| `vectorized_elementwise_kernel` · `void at::native::vectorized_elementwise_kernel<(int)4, at::native::rsqrt_kernel_cuda(at::TensorIteratorBase &)::[lambda() (instance 2)]::operator ()() const::[lambda() (instance 2)]::operator ()() const::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>>(int, T2, T3)` · grid 1 × 1 × 1 · block 128 × 1 × 1 | 1.00 | 0.001 |

#### Dense FFN · 0.690 ms

| Kernel | 调用/卡/步 | 累计 ms/卡/步 |
| --- | --- | --- |
| `nvjet_tst_256x128_64x4_1x2_h_bz_coopA_TNT` · grid 2 × 66 × 1 · block 384 × 1 × 1 | 2.00 | 0.300 |
| `ncclDevKernel_AllGather_RING_LL` · `ncclDevKernel_AllGather_RING_LL(ncclDevKernelArgsStorage<(unsigned long)4096>)` · grid 24 × 1 × 1 · block 544 × 1 × 1 | 1.00 | 0.161 |
| `ncclDevKernel_ReduceScatter_Sum_bf16_RING_LL` · `ncclDevKernel_ReduceScatter_Sum_bf16_RING_LL(ncclDevKernelArgsStorage<(unsigned long)4096>)` · grid 24 × 1 × 1 · block 544 × 1 × 1 | 1.00 | 0.154 |
| `situ_and_mul_kernel` · `void vllm::situ_and_mul_kernel<c10::BFloat16>(T1 *, const T1 *, int, float, float, const long *)` · grid 8,192 × 1 × 1 · block 1,024 × 1 × 1 | 1.00 | 0.070 |
| `vectorized_elementwise_kernel` · `void at::native::vectorized_elementwise_kernel<(int)8, at::native::bfloat16_copy_kernel_cuda(at::TensorIteratorBase &)::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>>(int, T2, T3)` · grid 3,072 × 1 × 1 · block 128 × 1 × 1 | 1.00 | 0.004 |

#### FFN 后 RMSNorm · 0.045 ms

| Kernel | 调用/卡/步 | 累计 ms/卡/步 |
| --- | --- | --- |
| `elementwise_kernel` · `void at::native::elementwise_kernel<(int)128, (int)2, void at::native::gpu_kernel_impl_nocast<at::native::BinaryFunctor<float, float, float, at::native::binary_internal::MulFunctor<float>>>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3)` · grid 12,288 × 1 × 1 · block 128 × 1 × 1 | 2.00 | 0.018 |
| `unrolled_elementwise_kernel` · `void at::native::unrolled_elementwise_kernel<at::native::direct_copy_kernel_cuda(at::TensorIteratorBase &)::[lambda() (instance 3)]::operator ()() const::[lambda() (instance 7)]::operator ()() const::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>, (int)4, TrivialOffsetCalculator<(int)1, unsigned int>, TrivialOffsetCalculator<(int)1, unsigned int>, at::native::memory::LoadWithCast<(int)1>, at::native::memory::StoreWithCast<(int)1>>(int, T1, T2, T4, T5, T6, T7)` · grid 6,144 × 1 × 1 · block 128 × 1 × 1 | 1.00 | 0.009 |
| `reduce_kernel` · `void at::native::reduce_kernel<(int)512, (int)1, at::native::ReduceOp<float, at::native::MeanOps<float, float, float, float>, unsigned int, float, (int)4, (int)4>>(T3)` · grid 64 × 1 × 1 · block 32 × 16 × 1 | 1.00 | 0.008 |
| `vectorized_elementwise_kernel` · `void at::native::vectorized_elementwise_kernel<(int)4, void at::native::<unnamed>::pow_tensor_scalar_kernel_impl<float, float>(at::TensorIteratorBase &, T2)::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>>(int, T2, T3)` · grid 3,072 × 1 × 1 · block 128 × 1 × 1 | 1.00 | 0.005 |
| `unrolled_elementwise_kernel` · `void at::native::unrolled_elementwise_kernel<at::native::direct_copy_kernel_cuda(at::TensorIteratorBase &)::[lambda() (instance 3)]::operator ()() const::[lambda() (instance 7)]::operator ()() const::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>, (int)4, TrivialOffsetCalculator<(int)1, unsigned int>, TrivialOffsetCalculator<(int)1, unsigned int>, at::native::memory::LoadWithCast<(int)1>, at::native::memory::StoreWithCast<(int)1>>(int, T1, T2, T4, T5, T6, T7)` · grid 6 × 1 × 1 · block 128 × 1 × 1 | 1.00 | 0.003 |
| `vectorized_elementwise_kernel` · `void at::native::vectorized_elementwise_kernel<(int)4, at::native::CUDAFunctorOnSelf_add<float>, std::array<char *, (unsigned long)2>>(int, T2, T3)` · grid 1 × 1 × 1 · block 128 × 1 × 1 | 1.00 | 0.001 |
| `vectorized_elementwise_kernel` · `void at::native::vectorized_elementwise_kernel<(int)4, at::native::rsqrt_kernel_cuda(at::TensorIteratorBase &)::[lambda() (instance 2)]::operator ()() const::[lambda() (instance 2)]::operator ()() const::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>>(int, T2, T3)` · grid 1 × 1 × 1 · block 128 × 1 × 1 | 1.00 | 0.001 |

### L01 · SWA + MoE

该层 kernel 累计 **1.718 ms/卡/步**，有效 208.0 TFLOP/s/卡。

- **输入 RMSNorm** · 0.036 ms
- **Attention** · 0.664 ms
- **Attention 后 RMSNorm** · 0.045 ms
- **FFN 前 RMSNorm** · 0.007 ms
- **Router (FP32)** · 0.022 ms
- **路由包写入** · 0.003 ms
- **融合前投影** · 0.066 ms
- **共享 SiTU 与 latent 写入** · 0.015 ms
- **Routed BF16 MegaMoE** · 0.789 ms
- **融合回投影** · 0.043 ms

#### 输入 RMSNorm · 0.036 ms

| Kernel | 调用/卡/步 | 累计 ms/卡/步 |
| --- | --- | --- |
| `elementwise_kernel` · `void at::native::elementwise_kernel<(int)128, (int)2, void at::native::gpu_kernel_impl_nocast<at::native::BinaryFunctor<float, float, float, at::native::binary_internal::MulFunctor<float>>>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3)` · grid 12,288 × 1 × 1 · block 128 × 1 × 1 | 2.00 | 0.018 |
| `reduce_kernel` · `void at::native::reduce_kernel<(int)512, (int)1, at::native::ReduceOp<float, at::native::MeanOps<float, float, float, float>, unsigned int, float, (int)4, (int)4>>(T3)` · grid 64 × 1 × 1 · block 32 × 16 × 1 | 1.00 | 0.008 |
| `vectorized_elementwise_kernel` · `void at::native::vectorized_elementwise_kernel<(int)4, void at::native::<unnamed>::pow_tensor_scalar_kernel_impl<float, float>(at::TensorIteratorBase &, T2)::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>>(int, T2, T3)` · grid 3,072 × 1 × 1 · block 128 × 1 × 1 | 1.00 | 0.005 |
| `unrolled_elementwise_kernel` · `void at::native::unrolled_elementwise_kernel<at::native::direct_copy_kernel_cuda(at::TensorIteratorBase &)::[lambda() (instance 3)]::operator ()() const::[lambda() (instance 7)]::operator ()() const::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>, (int)4, TrivialOffsetCalculator<(int)1, unsigned int>, TrivialOffsetCalculator<(int)1, unsigned int>, at::native::memory::LoadWithCast<(int)1>, at::native::memory::StoreWithCast<(int)1>>(int, T1, T2, T4, T5, T6, T7)` · grid 6 × 1 × 1 · block 128 × 1 × 1 | 1.00 | 0.003 |
| `vectorized_elementwise_kernel` · `void at::native::vectorized_elementwise_kernel<(int)4, at::native::CUDAFunctorOnSelf_add<float>, std::array<char *, (unsigned long)2>>(int, T2, T3)` · grid 1 × 1 × 1 · block 128 × 1 × 1 | 1.00 | 0.001 |
| `vectorized_elementwise_kernel` · `void at::native::vectorized_elementwise_kernel<(int)4, at::native::rsqrt_kernel_cuda(at::TensorIteratorBase &)::[lambda() (instance 2)]::operator ()() const::[lambda() (instance 2)]::operator ()() const::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>>(int, T2, T3)` · grid 1 × 1 × 1 · block 128 × 1 × 1 | 1.00 | 0.001 |

#### Attention · 0.664 ms

| Kernel | 调用/卡/步 | 累计 ms/卡/步 |
| --- | --- | --- |
| `ncclDevKernel_AllGather_RING_LL` · `ncclDevKernel_AllGather_RING_LL(ncclDevKernelArgsStorage<(unsigned long)4096>)` · grid 24 × 1 × 1 · block 544 × 1 × 1 | 1.00 | 0.159 |
| `ncclDevKernel_ReduceScatter_Sum_bf16_RING_LL` · `ncclDevKernel_ReduceScatter_Sum_bf16_RING_LL(ncclDevKernelArgsStorage<(unsigned long)4096>)` · grid 24 × 1 × 1 · block 544 × 1 × 1 | 1.00 | 0.153 |
| `nvjet_tst_256x128_64x4_1x2_h_bz_coopA_TNT` · grid 2 × 66 × 1 · block 384 × 1 × 1 | 2.00 | 0.120 |
| `device_kernel` · `void cutlass::device_kernel<flash::enable_sm90_or_later<flash::FlashAttnFwdSm90<flash::CollectiveMainloopFwdSm90<(int)2, cute::tuple<cute::C<(int)1>, cute::C<(int)1>, cute::C<(int)1>>, cute::tuple<cute::C<(int)128>, cute::C<(int)128>, cute::C<(int)128>>, (int)128, cutlass::bfloat16_t, float, cutlass::arch::Sm90, (bool)0, (bool)1, (bool)0, (bool)1, (bool)1, (bool)0, (bool)0, (bool)1, (bool)1, (bool)1, (bool)0, (bool)0, cutlass::bfloat16_t, (int)1>, flash::CollectiveEpilogueFwd<cute::tuple<cute::C<(int)128>, cute::C<(int)128>, cute::C<(int)128>>, cute::tuple<cute::C<(int)1>, cute::C<(int)1>, cute::C<(int)1>>, cutlass::bfloat16_t, cutlass::arch::Sm90, (int)256, (bool)1, (bool)1, (bool)0, (bool)0, (int)1>, flash::VarlenDynamicPersistentTileScheduler<(int)128, (int)128, (int)256, (int)128, (bool)0, (bool)1, (bool)1, (bool)1, (bool)0, (bool)1>>>>(T1::Params)` · grid 132 × 1 × 1 · block 384 × 1 × 1 | 1.00 | 0.045 |
| `elementwise_kernel` · `void at::native::elementwise_kernel<(int)128, (int)2, void at::native::gpu_kernel_impl_nocast<at::native::BinaryFunctor<float, float, float, at::native::binary_internal::MulFunctor<float>>>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3)` · grid 24,576 × 1 × 1 · block 128 × 1 × 1 | 2.00 | 0.039 |
| `elementwise_kernel` · `void at::native::elementwise_kernel<(int)128, (int)4, void at::native::gpu_kernel_impl<at::native::direct_copy_kernel_cuda(at::TensorIteratorBase &)::[lambda() (instance 3)]::operator ()() const::[lambda() (instance 7)]::operator ()() const::[lambda(float) (instance 1)]>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3)` · grid 12,288 × 1 × 1 · block 128 × 1 × 1 | 1.00 | 0.024 |
| `device_kernel` · `void cutlass::device_kernel<flash::enable_sm90_or_later<flash::FlashAttnFwdSm90<flash::CollectiveMainloopFwdSm90<(int)2, cute::tuple<cute::C<(int)1>, cute::C<(int)1>, cute::C<(int)1>>, cute::tuple<cute::C<(int)128>, cute::C<(int)160>, cute::C<(int)128>>, (int)128, cutlass::bfloat16_t, float, cutlass::arch::Sm90, (bool)0, (bool)0, (bool)0, (bool)1, (bool)0, (bool)0, (bool)0, (bool)1, (bool)1, (bool)1, (bool)0, (bool)0, cutlass::bfloat16_t, (int)1>, flash::CollectiveEpilogueFwd<cute::tuple<cute::C<(int)128>, cute::C<(int)128>, cute::C<(int)160>>, cute::tuple<cute::C<(int)1>, cute::C<(int)1>, cute::C<(int)1>>, cutlass::bfloat16_t, cutlass::arch::Sm90, (int)256, (bool)1, (bool)1, (bool)0, (bool)0, (int)1>, flash::VarlenDynamicPersistentTileScheduler<(int)128, (int)160, (int)256, (int)128, (bool)0, (bool)1, (bool)1, (bool)0, (bool)0, (bool)1>>>>(T1::Params)` · grid 132 × 1 × 1 · block 384 × 1 × 1 | 1.00 | 0.020 |
| `reduce_kernel` · `void at::native::reduce_kernel<(int)512, (int)1, at::native::ReduceOp<float, at::native::MeanOps<float, float, float, float>, unsigned int, float, (int)4, (int)4>>(T3)` · grid 3,072 × 1 × 1 · block 32 × 16 × 1 | 1.00 | 0.014 |
| `reshape_and_cache_flash_kernel` · `void vllm::reshape_and_cache_flash_kernel<__nv_bfloat16, __nv_bfloat16, (vllm::Fp8KVCacheDataType)0>(const T1 *, const T1 *, T2 *, T2 *, const long *, long, long, long, long, long, int, int, int, const float *, const float *, int)` · grid 8,192 × 1 × 1 · block 128 × 1 × 1 | 1.00 | 0.013 |
| `vectorized_elementwise_kernel` · `void at::native::vectorized_elementwise_kernel<(int)4, void at::native::<unnamed>::pow_tensor_scalar_kernel_impl<float, float>(at::TensorIteratorBase &, T2)::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>>(int, T2, T3)` · grid 6,144 × 1 × 1 · block 128 × 1 × 1 | 1.00 | 0.011 |
| `merge_attn_states_kernel` · `void vllm::merge_attn_states_kernel<__nv_bfloat16, (unsigned int)128>(T1 *, float *, const T1 *, const float *, const T1 *, const float *, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int)` · grid 6,144 × 1 × 1 · block 128 × 1 × 1 | 1.00 | 0.010 |
| `vectorized_elementwise_kernel` · `void at::native::vectorized_elementwise_kernel<(int)8, at::native::bfloat16_copy_kernel_cuda(at::TensorIteratorBase &)::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>>(int, T2, T3)` · grid 6,144 × 1 × 1 · block 128 × 1 × 1 | 1.00 | 0.009 |
| `elementwise_kernel` · `void at::native::elementwise_kernel<(int)128, (int)2, void at::native::gpu_kernel_impl_nocast<at::native::BinaryFunctor<float, float, float, at::native::binary_internal::MulFunctor<float>>>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3)` · grid 4,096 × 1 × 1 · block 128 × 1 × 1 | 2.00 | 0.008 |
| `rotary_embedding_kernel` · `void vllm::rotary_embedding_kernel<float, (bool)1>(const long *, T1 *, T1 *, const T1 *, int, long, long, long, int, int, int)` · grid 8,192 × 1 × 1 · block 96 × 1 × 1 | 1.00 | 0.007 |
| `elementwise_kernel` · `void at::native::elementwise_kernel<(int)128, (int)4, void at::native::gpu_kernel_impl<at::native::direct_copy_kernel_cuda(at::TensorIteratorBase &)::[lambda() (instance 3)]::operator ()() const::[lambda() (instance 7)]::operator ()() const::[lambda(float) (instance 1)]>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3)` · grid 2,048 × 1 × 1 · block 128 × 1 × 1 | 1.00 | 0.006 |
| `vectorized_elementwise_kernel` · `void at::native::vectorized_elementwise_kernel<(int)8, at::native::bfloat16_copy_kernel_cuda(at::TensorIteratorBase &)::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>>(int, T2, T3)` · grid 3,072 × 1 × 1 · block 128 × 1 × 1 | 1.00 | 0.004 |

#### Attention 后 RMSNorm · 0.045 ms

| Kernel | 调用/卡/步 | 累计 ms/卡/步 |
| --- | --- | --- |
| `elementwise_kernel` · `void at::native::elementwise_kernel<(int)128, (int)2, void at::native::gpu_kernel_impl_nocast<at::native::BinaryFunctor<float, float, float, at::native::binary_internal::MulFunctor<float>>>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3)` · grid 12,288 × 1 × 1 · block 128 × 1 × 1 | 2.00 | 0.018 |
| `unrolled_elementwise_kernel` · `void at::native::unrolled_elementwise_kernel<at::native::direct_copy_kernel_cuda(at::TensorIteratorBase &)::[lambda() (instance 3)]::operator ()() const::[lambda() (instance 7)]::operator ()() const::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>, (int)4, TrivialOffsetCalculator<(int)1, unsigned int>, TrivialOffsetCalculator<(int)1, unsigned int>, at::native::memory::LoadWithCast<(int)1>, at::native::memory::StoreWithCast<(int)1>>(int, T1, T2, T4, T5, T6, T7)` · grid 6,144 × 1 × 1 · block 128 × 1 × 1 | 1.00 | 0.008 |
| `reduce_kernel` · `void at::native::reduce_kernel<(int)512, (int)1, at::native::ReduceOp<float, at::native::MeanOps<float, float, float, float>, unsigned int, float, (int)4, (int)4>>(T3)` · grid 64 × 1 × 1 · block 32 × 16 × 1 | 1.00 | 0.008 |
| `vectorized_elementwise_kernel` · `void at::native::vectorized_elementwise_kernel<(int)4, void at::native::<unnamed>::pow_tensor_scalar_kernel_impl<float, float>(at::TensorIteratorBase &, T2)::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>>(int, T2, T3)` · grid 3,072 × 1 × 1 · block 128 × 1 × 1 | 1.00 | 0.005 |
| `unrolled_elementwise_kernel` · `void at::native::unrolled_elementwise_kernel<at::native::direct_copy_kernel_cuda(at::TensorIteratorBase &)::[lambda() (instance 3)]::operator ()() const::[lambda() (instance 7)]::operator ()() const::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>, (int)4, TrivialOffsetCalculator<(int)1, unsigned int>, TrivialOffsetCalculator<(int)1, unsigned int>, at::native::memory::LoadWithCast<(int)1>, at::native::memory::StoreWithCast<(int)1>>(int, T1, T2, T4, T5, T6, T7)` · grid 6 × 1 × 1 · block 128 × 1 × 1 | 1.00 | 0.003 |
| `vectorized_elementwise_kernel` · `void at::native::vectorized_elementwise_kernel<(int)4, at::native::CUDAFunctorOnSelf_add<float>, std::array<char *, (unsigned long)2>>(int, T2, T3)` · grid 1 × 1 × 1 · block 128 × 1 × 1 | 1.00 | 0.001 |
| `vectorized_elementwise_kernel` · `void at::native::vectorized_elementwise_kernel<(int)4, at::native::rsqrt_kernel_cuda(at::TensorIteratorBase &)::[lambda() (instance 2)]::operator ()() const::[lambda() (instance 2)]::operator ()() const::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>>(int, T2, T3)` · grid 1 × 1 × 1 · block 128 × 1 × 1 | 1.00 | 0.001 |

#### FFN 前 RMSNorm · 0.007 ms

| Kernel | 调用/卡/步 | 累计 ms/卡/步 |
| --- | --- | --- |
| `dual_rms_kernel` · `void ubiq::rmsnorm::<unnamed>::dual_rms_kernel<(int)3072, (int)256, (bool)1, (bool)1, (bool)0, float, __nv_bfloat16>(const T6 *, const T7 *, float *, __nv_bfloat16 *, float, bool, int)` · grid 1,024 × 1 × 1 · block 256 × 1 × 1 | 1.00 | 0.007 |

#### Router (FP32) · 0.022 ms

| Kernel | 调用/卡/步 | 累计 ms/卡/步 |
| --- | --- | --- |
| `gemm_bf16xfp32_kernel` · `void ubiq::router_gemm::kernels::gemm_bf16xfp32_kernel<cutlass::bfloat16_t, float, float, cute::TiledMMA<cute::MMA_Atom<cute::SM90::GMMA::MMA_64x64x16_F32BF16BF16_SS<(cute::SM90::GMMA::Major)0, (cute::SM90::GMMA::Major)0, (cute::SM90::GMMA::ScaleIn)1, (cute::SM90::GMMA::ScaleIn)1>>, cute::Layout<cute::tuple<cute::C<(int)1>, cute::C<(int)1>, cute::C<(int)1>>, cute::tuple<cute::C<(int)0>, cute::C<(int)0>, cute::C<(int)0>>>, cute::tuple<cute::Underscore, cute::Underscore, cute::Underscore>>, cute::TiledCopy<cute::Copy_Atom<cute::Copy_Traits<cute::SM90_TMA_LOAD, cute::C<(int)65536>, cute::AuxTmaParams<cute::tuple<cute::ScaledBasis<cute::C<(int)1>, (int)1>, cute::ScaledBasis<cute::C<(int)1>, (int)0>>, const cute::Layout<cute::tuple<cute::C<(int)64>, cute::C<(int)64>>, cute::tuple<cute::ScaledBasis<cute::C<(int)1>, (int)1>, cute::ScaledBasis<cute::C<(int)1>, (int)0>>> &, const cute::Swizzle<(int)3, (int)4, (int)3> &>>, cutlass::bfloat16_t>, cute::Layout<cute::tuple<cute::C<(int)1>, cute::tuple<cute::tuple<cute::tuple<cute::C<(int)64>, cute::C<(int)64>>, cute::C<(int)2>>>>, cute::tuple<cute::C<(int)0>, cute::tuple<cute::tuple<cute::tuple<cute::C<(int)64>, cute::C<(int)1>>, cute::C<(int)4096>>>>>, cute::tuple<cute::C<(int)64>, cute::C<(int)128>>>, cute::TiledCopy<cute::Copy_Atom<cute::Copy_Traits<cute::SM90_TMA_LOAD, cute::C<(int)65536>, cute::AuxTmaParams<cute::tuple<cute::ScaledBasis<cute::C<(int)1>, (int)1>, cute::ScaledBasis<cute::C<(int)1>, (int)0>>, const cute::Layout<cute::tuple<cute::C<(int)64>, cute::C<(int)64>>, cute::tuple<cute::ScaledBasis<cute::C<(int)1>, (int)1>, cute::ScaledBasis<cute::C<(int)1>, (int)0>>> &, const cute::Swizzle<(int)3, (int)4, (int)3> &>>, cutlass::bfloat16_t>, cute::Layout<cute::tuple<cute::C<(int)1>, cute::tuple<cute::tuple<cute::tuple<cute::C<(int)64>, cute::C<(int)64>>, cute::C<(int)2>>>>, cute::tuple<cute::C<(int)0>, cute::tuple<cute::tuple<cute::tuple<cute::C<(int)64>, cute::C<(int)1>>, cute::C<(int)4096>>>>>, cute::tuple<cute::C<(int)64>, cute::C<(int)128>>>, cute::TiledCopy<cute::Copy_Atom<cute::Copy_Traits<cute::SM90_TMA_LOAD, cute::C<(int)65536>, cute::AuxTmaParams<cute::tuple<cute::ScaledBasis<cute::C<(int)1>, (int)1>, cute::ScaledBasis<cute::C<(int)1>, (int)0>>, const cute::Layout<cute::tuple<cute::C<(int)64>, cute::C<(int)64>>, cute::tuple<cute::ScaledBasis<cute::C<(int)1>, (int)1>, cute::ScaledBasis<cute::C<(int)1>, (int)0>>> &, const cute::Swizzle<(int)3, (int)4, (int)3> &>>, cutlass::bfloat16_t>, cute::Layout<cute::tuple<cute::C<(int)1>, cute::tuple<cute::tuple<cute::tuple<cute::C<(int)64>, cute::C<(int)64>>, cute::C<(int)2>>>>, cute::tuple<cute::C<(int)0>, cute::tuple<cute::tuple<cute::tuple<cute::C<(int)64>, cute::C<(int)1>>, cute::C<(int)4096>>>>>, cute::tuple<cute::C<(int)64>, cute::C<(int)128>>>, cute::TiledCopy<cute::Copy_Atom<cute::Copy_Traits<cute::SM90_TMA_STORE, cute::C<(int)8192>, cute::AuxTmaParams<cute::tuple<cute::ScaledBasis<cute::C<(int)1>, (int)0>, cute::ScaledBasis<cute::C<(int)1>, (int)1>, cute::ScaledBasis<cute::C<(int)1>, (int)2>>, const cute::Layout<cute::tuple<cute::C<(int)32>, cute::C<(int)8>, cute::C<(int)1>>, cute::tuple<cute::ScaledBasis<cute::C<(int)1>, (int)0>, cute::ScaledBasis<cute::C<(int)1>, (int)1>, cute::ScaledBasis<cute::C<(int)1>, (int)2>>> &, const cute::Swizzle<(int)3, (int)4, (int)3> &>>, float>, cute::Layout<cute::tuple<cute::C<(int)1>, cute::tuple<cute::tuple<cute::tuple<cute::C<(int)32>, cute::C<(int)8>>, cute::tuple<cute::C<(int)2>, cute::C<(int)8>>>>>, cute::tuple<cute::C<(int)0>, cute::tuple<cute::tuple<cute::tuple<cute::C<(int)1>, cute::C<(int)64>>, cute::tuple<cute::C<(int)32>, cute::C<(int)512>>>>>>, cute::tuple<cute::C<(int)64>, cute::C<(int)64>>>, (int)64, (int)64, (int)128, (int)3, (int)1, cute::ComposedLayout<cute::Swizzle<(int)3, (int)4, (int)3>, cute::smem_ptr_flag_bits<(int)16>, cute::Layout<cute::tuple<cute::tuple<cute::C<(int)8>, cute::C<(int)8>>, cute::tuple<cute::C<(int)64>, cute::C<(int)2>>, cute::tuple<cute::C<(int)1>, cute::C<(int)3>>>, cute::tuple<cute::tuple<cute::C<(int)64>, cute::C<(int)512>>, cute::tuple<cute::C<(int)1>, cute::C<(int)4096>>, cute::tuple<cute::C<(int)0>, cute::C<(int)8192>>>>>, cute::ComposedLayout<cute::Swizzle<(int)3, (int)4, (int)3>, cute::smem_ptr_flag_bits<(int)16>, cute::Layout<cute::tuple<cute::tuple<cute::C<(int)8>, cute::C<(int)8>>, cute::tuple<cute::C<(int)64>, cute::C<(int)2>>, cute::tuple<cute::C<(int)1>, cute::C<(int)1>>, cute::tuple<cute::C<(int)1>, cute::C<(int)2>>, cute::tuple<cute::C<(int)1>, cute::C<(int)3>>>, cute::tuple<cute::tuple<cute::C<(int)64>, cute::C<(int)512>>, cute::tuple<cute::C<(int)1>, cute::C<(int)4096>>, cute::tuple<cute::C<(int)0>, cute::C<(int)0>>, cute::tuple<cute::C<(int)0>, cute::C<(int)8192>>, cute::tuple<cute::C<(int)0>, cute::C<(int)16384>>>>>, cute::ComposedLayout<cute::Swizzle<(int)3, (int)4, (int)3>, cute::smem_ptr_flag_bits<(int)32>, cute::Layout<cute::tuple<cute::tuple<cute::C<(int)32>, cute::C<(int)2>>, cute::tuple<cute::C<(int)8>, cute::C<(int)8>>, cute::tuple<cute::C<(int)1>, cute::C<(int)1>>>, cute::tuple<cute::tuple<cute::C<(int)1>, cute::C<(int)256>>, cute::tuple<cute::C<(int)32>, cute::C<(int)512>>, cute::tuple<cute::C<(int)0>, cute::C<(int)0>>>>>, (int)4, (int)1, (int)14>(T5, T6, T7, T8, int, int, int, float, cutlass::FastDivmod, cutlass::FastDivmod, const float *, const T1 *, float *, int)` · grid 128 × 1 × 1 · block 256 × 1 × 1 | 1.00 | 0.017 |
| `route_kernel` · `void ubiq::router_warp::route_kernel<(int)512, (int)12, (int)2, ubiq::router_warp::SplitOutput<int>>(const float *, const float *, T4, float *, int, int, long, long, float)` · grid 512 × 1 × 1 · block 64 × 1 × 1 | 1.00 | 0.005 |

#### 路由包写入 · 0.003 ms

| Kernel | 调用/卡/步 | 累计 ms/卡/步 |
| --- | --- | --- |
| `unrolled_elementwise_kernel` · `void at::native::unrolled_elementwise_kernel<at::native::direct_copy_kernel_cuda(at::TensorIteratorBase &)::[lambda() (instance 3)]::operator ()() const::[lambda() (instance 4)]::operator ()() const::[lambda(long) (instance 1)], std::array<char *, (unsigned long)2>, (int)4, TrivialOffsetCalculator<(int)1, unsigned int>, TrivialOffsetCalculator<(int)1, unsigned int>, at::native::memory::LoadWithCast<(int)1>, at::native::memory::StoreWithCast<(int)1>>(int, T1, T2, T4, T5, T6, T7)` · grid 24 × 1 × 1 · block 128 × 1 × 1 | 1.00 | 0.003 |

#### 融合前投影 · 0.066 ms

| Kernel | 调用/卡/步 | 累计 ms/卡/步 |
| --- | --- | --- |
| `nvjet_tst_256x128_64x4_1x2_h_bz_coopA_TNT` · grid 2 × 66 × 1 · block 384 × 1 × 1 | 1.00 | 0.066 |

#### 共享 SiTU 与 latent 写入 · 0.015 ms

| Kernel | 调用/卡/步 | 累计 ms/卡/步 |
| --- | --- | --- |
| `_pack_latent_and_shared` · grid 1,024 × 18 × 1 · block 128 × 1 × 1 | 1.00 | 0.015 |

#### Routed BF16 MegaMoE · 0.789 ms

| Kernel | 调用/卡/步 | 累计 ms/卡/步 |
| --- | --- | --- |
| `sm90_bf16_mega_moe_l1_impl` · `void deep_gemm::sm90_bf16_mega_moe_l1_impl<(unsigned int)1024, (unsigned int)1536, (unsigned int)1536, (unsigned int)512, (unsigned int)12, (unsigned int)64, (unsigned int)64, (unsigned int)128, (unsigned int)128, (unsigned int)110592, (unsigned int)0, (unsigned int)0, (unsigned int)3, (unsigned int)64, (unsigned int)64, (unsigned int)128, (unsigned int)132, (unsigned int)8, (float)inf, (bool)0, (bool)0, (bool)0, (bool)1, (float)10.0, (float)10.0, (bool)0>(void *, int *, unsigned int, deep_gemm::layout::SymBuffer<T18>, CUtensorMap_st, CUtensorMap_st, CUtensorMap_st, const float *, CUtensorMap_st, CUtensorMap_st, CUtensorMap_st, CUtensorMap_st, const float *)` · grid 132 × 1 × 1 · block 256 × 1 × 1 | 1.00 | 0.555 |
| `sm90_bf16_mega_moe_l2_impl` · `void deep_gemm::sm90_bf16_mega_moe_l2_impl<(unsigned int)1024, (unsigned int)1536, (unsigned int)1536, (unsigned int)512, (unsigned int)12, (unsigned int)64, (unsigned int)64, (unsigned int)128, (unsigned int)128, (unsigned int)110592, (unsigned int)0, (unsigned int)0, (unsigned int)3, (unsigned int)64, (unsigned int)64, (unsigned int)128, (unsigned int)132, (unsigned int)8, (float)inf, (bool)0, (bool)0, (bool)0, (bool)1, (float)10.0, (float)10.0, (bool)0, (bool)0, (bool)0>(void *, int *, unsigned int, deep_gemm::layout::SymBuffer<T18>, CUtensorMap_st, CUtensorMap_st, CUtensorMap_st, const float *, CUtensorMap_st, CUtensorMap_st, CUtensorMap_st, CUtensorMap_st, const float *)` · grid 132 × 1 × 1 · block 256 × 1 × 1 | 1.00 | 0.234 |

#### 融合回投影 · 0.043 ms

| Kernel | 调用/卡/步 | 累计 ms/卡/步 |
| --- | --- | --- |
| `nvjet_tst_192x128_64x5_1x2_h_bz_coopB_TNT` · grid 2 × 64 × 1 · block 384 × 1 × 1 | 1.00 | 0.038 |
| `elementwise_kernel` · `void at::native::elementwise_kernel<(int)128, (int)4, void at::native::gpu_kernel_impl_nocast<at::native::direct_copy_kernel_cuda(at::TensorIteratorBase &)::[lambda() (instance 3)]::operator ()() const::[lambda() (instance 12)]::operator ()() const::[lambda(c10::BFloat16) (instance 1)]>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3)` · grid 3,072 × 1 × 1 · block 128 × 1 × 1 | 1.00 | 0.005 |

### L04 · ISA 计算选块 + MoE

该层 kernel 累计 **3.306 ms/卡/步**，有效 141.4 TFLOP/s/卡。

- **输入 RMSNorm** · 0.037 ms
- **Attention** · 2.265 ms
- **Attention 后 RMSNorm** · 0.045 ms
- **FFN 前 RMSNorm** · 0.006 ms
- **Router (FP32)** · 0.022 ms
- **路由包写入** · 0.003 ms
- **融合前投影** · 0.066 ms
- **共享 SiTU 与 latent 写入** · 0.015 ms
- **Routed BF16 MegaMoE** · 0.774 ms
- **融合回投影** · 0.043 ms

#### 输入 RMSNorm · 0.037 ms

| Kernel | 调用/卡/步 | 累计 ms/卡/步 |
| --- | --- | --- |
| `elementwise_kernel` · `void at::native::elementwise_kernel<(int)128, (int)2, void at::native::gpu_kernel_impl_nocast<at::native::BinaryFunctor<float, float, float, at::native::binary_internal::MulFunctor<float>>>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3)` · grid 12,288 × 1 × 1 · block 128 × 1 × 1 | 2.00 | 0.018 |
| `reduce_kernel` · `void at::native::reduce_kernel<(int)512, (int)1, at::native::ReduceOp<float, at::native::MeanOps<float, float, float, float>, unsigned int, float, (int)4, (int)4>>(T3)` · grid 64 × 1 × 1 · block 32 × 16 × 1 | 1.00 | 0.008 |
| `vectorized_elementwise_kernel` · `void at::native::vectorized_elementwise_kernel<(int)4, void at::native::<unnamed>::pow_tensor_scalar_kernel_impl<float, float>(at::TensorIteratorBase &, T2)::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>>(int, T2, T3)` · grid 3,072 × 1 × 1 · block 128 × 1 × 1 | 1.00 | 0.005 |
| `unrolled_elementwise_kernel` · `void at::native::unrolled_elementwise_kernel<at::native::direct_copy_kernel_cuda(at::TensorIteratorBase &)::[lambda() (instance 3)]::operator ()() const::[lambda() (instance 7)]::operator ()() const::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>, (int)4, TrivialOffsetCalculator<(int)1, unsigned int>, TrivialOffsetCalculator<(int)1, unsigned int>, at::native::memory::LoadWithCast<(int)1>, at::native::memory::StoreWithCast<(int)1>>(int, T1, T2, T4, T5, T6, T7)` · grid 6 × 1 × 1 · block 128 × 1 × 1 | 1.00 | 0.003 |
| `vectorized_elementwise_kernel` · `void at::native::vectorized_elementwise_kernel<(int)4, at::native::CUDAFunctorOnSelf_add<float>, std::array<char *, (unsigned long)2>>(int, T2, T3)` · grid 1 × 1 × 1 · block 128 × 1 × 1 | 1.00 | 0.001 |
| `vectorized_elementwise_kernel` · `void at::native::vectorized_elementwise_kernel<(int)4, at::native::rsqrt_kernel_cuda(at::TensorIteratorBase &)::[lambda() (instance 2)]::operator ()() const::[lambda() (instance 2)]::operator ()() const::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>>(int, T2, T3)` · grid 1 × 1 × 1 · block 128 × 1 × 1 | 1.00 | 0.001 |

#### Attention · 2.265 ms

| Kernel | 调用/卡/步 | 累计 ms/卡/步 |
| --- | --- | --- |
| `sparse_gqa_paged_packed_partial_sm90_kernel` · grid 8,192 × 1 × 1 · block 384 × 1 × 1 | 1.00 | 1.040 |
| `ncclDevKernel_ReduceScatter_Sum_bf16_RING_LL` · `ncclDevKernel_ReduceScatter_Sum_bf16_RING_LL(ncclDevKernelArgsStorage<(unsigned long)4096>)` · grid 24 × 1 × 1 · block 544 × 1 × 1 | 1.00 | 0.239 |
| `ncclDevKernel_AllGather_RING_LL` · `ncclDevKernel_AllGather_RING_LL(ncclDevKernelArgsStorage<(unsigned long)4096>)` · grid 24 × 1 × 1 · block 544 × 1 × 1 | 1.00 | 0.157 |
| `score_mean_prefill` · `void ubiq::isa::<unnamed>::score_mean_prefill<(int)8, (int)0, (int)128, (bool)1>(const __nv_bfloat16 *, const __nv_bfloat16 *, const __nv_bfloat16 *, const int *, float *, int, int, int, int, int, int, int, int, float, bool, const int *, int, int, const int *, int, int *, int)` · grid 2 × 1 × 512 · block 128 × 1 × 1 | 1.00 | 0.154 |
| `nvjet_tst_192x192_64x4_1x2_h_bz_coopB_TNN` · grid 2 × 66 × 1 · block 384 × 1 × 1 | 1.00 | 0.152 |
| `select_register_kernel` · `void ubiq::deepselect::detail::select_register_kernel<(int)8, (int)256, (int)544, (bool)0, (int)4, (bool)0, (bool)0>(const float *, const int *, int *, int *, int, long, int, int, const int *, float *, int, const int *, int, unsigned int *, int)` · grid 16,384 × 1 × 1 · block 256 × 1 × 1 | 1.00 | 0.131 |
| `nvjet_tst_256x128_64x4_1x2_h_bz_coopA_TNT` · grid 2 × 66 × 1 · block 384 × 1 × 1 | 1.00 | 0.055 |
| `vectorized_layer_norm_kernel` · `void at::native::<unnamed>::vectorized_layer_norm_kernel<c10::BFloat16, float, (bool)1>(int, T2, const T1 *, const T1 *, const T1 *, T2 *, T2 *, T1 *)` · grid 65,536 × 1 × 1 · block 32 × 4 × 1 | 1.00 | 0.042 |
| `_indexer_norm_rope` · grid 8,192 × 8 × 1 · block 128 × 1 × 1 | 1.00 | 0.041 |
| `elementwise_kernel` · `void at::native::elementwise_kernel<(int)128, (int)2, void at::native::gpu_kernel_impl_nocast<at::native::BinaryFunctor<float, float, float, at::native::binary_internal::MulFunctor<float>>>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3)` · grid 24,576 × 1 × 1 · block 128 × 1 × 1 | 2.00 | 0.039 |
| `_apply_sink_key_kernel` · grid 12,288 × 1 × 1 · block 128 × 1 × 1 | 1.00 | 0.030 |
| `elementwise_kernel` · `void at::native::elementwise_kernel<(int)128, (int)4, void at::native::gpu_kernel_impl<at::native::direct_copy_kernel_cuda(at::TensorIteratorBase &)::[lambda() (instance 3)]::operator ()() const::[lambda() (instance 7)]::operator ()() const::[lambda(float) (instance 1)]>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3)` · grid 12,288 × 1 × 1 · block 128 × 1 × 1 | 1.00 | 0.023 |
| `elementwise_kernel` · `void at::native::elementwise_kernel<(int)128, (int)4, void at::native::gpu_kernel_impl_nocast<at::native::direct_copy_kernel_cuda(at::TensorIteratorBase &)::[lambda() (instance 3)]::operator ()() const::[lambda() (instance 12)]::operator ()() const::[lambda(c10::BFloat16) (instance 1)]>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3)` · grid 16,384 × 1 × 1 · block 128 × 1 × 1 | 1.00 | 0.022 |
| `elementwise_kernel` · `void at::native::elementwise_kernel<(int)128, (int)4, void at::native::gpu_kernel_impl_nocast<at::native::<unnamed>::where_kernel_impl(at::TensorIterator &)::[lambda() (instance 1)]::operator ()() const::[lambda() (instance 3)]::operator ()() const::[lambda(bool, c10::BFloat16, c10::BFloat16) (instance 1)]>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3)` · grid 12,288 × 1 × 1 · block 128 × 1 × 1 | 1.00 | 0.016 |
| `reduce_kernel` · `void at::native::reduce_kernel<(int)512, (int)1, at::native::ReduceOp<float, at::native::MeanOps<float, float, float, float>, unsigned int, float, (int)4, (int)4>>(T3)` · grid 3,072 × 1 × 1 · block 32 × 16 × 1 | 1.00 | 0.014 |
| `reshape_and_cache_flash_kernel` · `void vllm::reshape_and_cache_flash_kernel<__nv_bfloat16, __nv_bfloat16, (vllm::Fp8KVCacheDataType)0>(const T1 *, const T1 *, T2 *, T2 *, const long *, long, long, long, long, long, int, int, int, const float *, const float *, int)` · grid 8,192 × 1 × 1 · block 128 × 1 × 1 | 1.00 | 0.012 |

#### Attention 后 RMSNorm · 0.045 ms

| Kernel | 调用/卡/步 | 累计 ms/卡/步 |
| --- | --- | --- |
| `elementwise_kernel` · `void at::native::elementwise_kernel<(int)128, (int)2, void at::native::gpu_kernel_impl_nocast<at::native::BinaryFunctor<float, float, float, at::native::binary_internal::MulFunctor<float>>>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3)` · grid 12,288 × 1 × 1 · block 128 × 1 × 1 | 2.00 | 0.018 |
| `unrolled_elementwise_kernel` · `void at::native::unrolled_elementwise_kernel<at::native::direct_copy_kernel_cuda(at::TensorIteratorBase &)::[lambda() (instance 3)]::operator ()() const::[lambda() (instance 7)]::operator ()() const::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>, (int)4, TrivialOffsetCalculator<(int)1, unsigned int>, TrivialOffsetCalculator<(int)1, unsigned int>, at::native::memory::LoadWithCast<(int)1>, at::native::memory::StoreWithCast<(int)1>>(int, T1, T2, T4, T5, T6, T7)` · grid 6,144 × 1 × 1 · block 128 × 1 × 1 | 1.00 | 0.008 |
| `reduce_kernel` · `void at::native::reduce_kernel<(int)512, (int)1, at::native::ReduceOp<float, at::native::MeanOps<float, float, float, float>, unsigned int, float, (int)4, (int)4>>(T3)` · grid 64 × 1 × 1 · block 32 × 16 × 1 | 1.00 | 0.008 |
| `vectorized_elementwise_kernel` · `void at::native::vectorized_elementwise_kernel<(int)4, void at::native::<unnamed>::pow_tensor_scalar_kernel_impl<float, float>(at::TensorIteratorBase &, T2)::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>>(int, T2, T3)` · grid 3,072 × 1 × 1 · block 128 × 1 × 1 | 1.00 | 0.005 |
| `unrolled_elementwise_kernel` · `void at::native::unrolled_elementwise_kernel<at::native::direct_copy_kernel_cuda(at::TensorIteratorBase &)::[lambda() (instance 3)]::operator ()() const::[lambda() (instance 7)]::operator ()() const::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>, (int)4, TrivialOffsetCalculator<(int)1, unsigned int>, TrivialOffsetCalculator<(int)1, unsigned int>, at::native::memory::LoadWithCast<(int)1>, at::native::memory::StoreWithCast<(int)1>>(int, T1, T2, T4, T5, T6, T7)` · grid 6 × 1 × 1 · block 128 × 1 × 1 | 1.00 | 0.003 |
| `vectorized_elementwise_kernel` · `void at::native::vectorized_elementwise_kernel<(int)4, at::native::CUDAFunctorOnSelf_add<float>, std::array<char *, (unsigned long)2>>(int, T2, T3)` · grid 1 × 1 × 1 · block 128 × 1 × 1 | 1.00 | 0.001 |
| `vectorized_elementwise_kernel` · `void at::native::vectorized_elementwise_kernel<(int)4, at::native::rsqrt_kernel_cuda(at::TensorIteratorBase &)::[lambda() (instance 2)]::operator ()() const::[lambda() (instance 2)]::operator ()() const::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>>(int, T2, T3)` · grid 1 × 1 × 1 · block 128 × 1 × 1 | 1.00 | 0.001 |

#### FFN 前 RMSNorm · 0.006 ms

| Kernel | 调用/卡/步 | 累计 ms/卡/步 |
| --- | --- | --- |
| `dual_rms_kernel` · `void ubiq::rmsnorm::<unnamed>::dual_rms_kernel<(int)3072, (int)256, (bool)1, (bool)1, (bool)0, float, __nv_bfloat16>(const T6 *, const T7 *, float *, __nv_bfloat16 *, float, bool, int)` · grid 1,024 × 1 × 1 · block 256 × 1 × 1 | 1.00 | 0.006 |

#### Router (FP32) · 0.022 ms

| Kernel | 调用/卡/步 | 累计 ms/卡/步 |
| --- | --- | --- |
| `gemm_bf16xfp32_kernel` · `void ubiq::router_gemm::kernels::gemm_bf16xfp32_kernel<cutlass::bfloat16_t, float, float, cute::TiledMMA<cute::MMA_Atom<cute::SM90::GMMA::MMA_64x64x16_F32BF16BF16_SS<(cute::SM90::GMMA::Major)0, (cute::SM90::GMMA::Major)0, (cute::SM90::GMMA::ScaleIn)1, (cute::SM90::GMMA::ScaleIn)1>>, cute::Layout<cute::tuple<cute::C<(int)1>, cute::C<(int)1>, cute::C<(int)1>>, cute::tuple<cute::C<(int)0>, cute::C<(int)0>, cute::C<(int)0>>>, cute::tuple<cute::Underscore, cute::Underscore, cute::Underscore>>, cute::TiledCopy<cute::Copy_Atom<cute::Copy_Traits<cute::SM90_TMA_LOAD, cute::C<(int)65536>, cute::AuxTmaParams<cute::tuple<cute::ScaledBasis<cute::C<(int)1>, (int)1>, cute::ScaledBasis<cute::C<(int)1>, (int)0>>, const cute::Layout<cute::tuple<cute::C<(int)64>, cute::C<(int)64>>, cute::tuple<cute::ScaledBasis<cute::C<(int)1>, (int)1>, cute::ScaledBasis<cute::C<(int)1>, (int)0>>> &, const cute::Swizzle<(int)3, (int)4, (int)3> &>>, cutlass::bfloat16_t>, cute::Layout<cute::tuple<cute::C<(int)1>, cute::tuple<cute::tuple<cute::tuple<cute::C<(int)64>, cute::C<(int)64>>, cute::C<(int)2>>>>, cute::tuple<cute::C<(int)0>, cute::tuple<cute::tuple<cute::tuple<cute::C<(int)64>, cute::C<(int)1>>, cute::C<(int)4096>>>>>, cute::tuple<cute::C<(int)64>, cute::C<(int)128>>>, cute::TiledCopy<cute::Copy_Atom<cute::Copy_Traits<cute::SM90_TMA_LOAD, cute::C<(int)65536>, cute::AuxTmaParams<cute::tuple<cute::ScaledBasis<cute::C<(int)1>, (int)1>, cute::ScaledBasis<cute::C<(int)1>, (int)0>>, const cute::Layout<cute::tuple<cute::C<(int)64>, cute::C<(int)64>>, cute::tuple<cute::ScaledBasis<cute::C<(int)1>, (int)1>, cute::ScaledBasis<cute::C<(int)1>, (int)0>>> &, const cute::Swizzle<(int)3, (int)4, (int)3> &>>, cutlass::bfloat16_t>, cute::Layout<cute::tuple<cute::C<(int)1>, cute::tuple<cute::tuple<cute::tuple<cute::C<(int)64>, cute::C<(int)64>>, cute::C<(int)2>>>>, cute::tuple<cute::C<(int)0>, cute::tuple<cute::tuple<cute::tuple<cute::C<(int)64>, cute::C<(int)1>>, cute::C<(int)4096>>>>>, cute::tuple<cute::C<(int)64>, cute::C<(int)128>>>, cute::TiledCopy<cute::Copy_Atom<cute::Copy_Traits<cute::SM90_TMA_LOAD, cute::C<(int)65536>, cute::AuxTmaParams<cute::tuple<cute::ScaledBasis<cute::C<(int)1>, (int)1>, cute::ScaledBasis<cute::C<(int)1>, (int)0>>, const cute::Layout<cute::tuple<cute::C<(int)64>, cute::C<(int)64>>, cute::tuple<cute::ScaledBasis<cute::C<(int)1>, (int)1>, cute::ScaledBasis<cute::C<(int)1>, (int)0>>> &, const cute::Swizzle<(int)3, (int)4, (int)3> &>>, cutlass::bfloat16_t>, cute::Layout<cute::tuple<cute::C<(int)1>, cute::tuple<cute::tuple<cute::tuple<cute::C<(int)64>, cute::C<(int)64>>, cute::C<(int)2>>>>, cute::tuple<cute::C<(int)0>, cute::tuple<cute::tuple<cute::tuple<cute::C<(int)64>, cute::C<(int)1>>, cute::C<(int)4096>>>>>, cute::tuple<cute::C<(int)64>, cute::C<(int)128>>>, cute::TiledCopy<cute::Copy_Atom<cute::Copy_Traits<cute::SM90_TMA_STORE, cute::C<(int)8192>, cute::AuxTmaParams<cute::tuple<cute::ScaledBasis<cute::C<(int)1>, (int)0>, cute::ScaledBasis<cute::C<(int)1>, (int)1>, cute::ScaledBasis<cute::C<(int)1>, (int)2>>, const cute::Layout<cute::tuple<cute::C<(int)32>, cute::C<(int)8>, cute::C<(int)1>>, cute::tuple<cute::ScaledBasis<cute::C<(int)1>, (int)0>, cute::ScaledBasis<cute::C<(int)1>, (int)1>, cute::ScaledBasis<cute::C<(int)1>, (int)2>>> &, const cute::Swizzle<(int)3, (int)4, (int)3> &>>, float>, cute::Layout<cute::tuple<cute::C<(int)1>, cute::tuple<cute::tuple<cute::tuple<cute::C<(int)32>, cute::C<(int)8>>, cute::tuple<cute::C<(int)2>, cute::C<(int)8>>>>>, cute::tuple<cute::C<(int)0>, cute::tuple<cute::tuple<cute::tuple<cute::C<(int)1>, cute::C<(int)64>>, cute::tuple<cute::C<(int)32>, cute::C<(int)512>>>>>>, cute::tuple<cute::C<(int)64>, cute::C<(int)64>>>, (int)64, (int)64, (int)128, (int)3, (int)1, cute::ComposedLayout<cute::Swizzle<(int)3, (int)4, (int)3>, cute::smem_ptr_flag_bits<(int)16>, cute::Layout<cute::tuple<cute::tuple<cute::C<(int)8>, cute::C<(int)8>>, cute::tuple<cute::C<(int)64>, cute::C<(int)2>>, cute::tuple<cute::C<(int)1>, cute::C<(int)3>>>, cute::tuple<cute::tuple<cute::C<(int)64>, cute::C<(int)512>>, cute::tuple<cute::C<(int)1>, cute::C<(int)4096>>, cute::tuple<cute::C<(int)0>, cute::C<(int)8192>>>>>, cute::ComposedLayout<cute::Swizzle<(int)3, (int)4, (int)3>, cute::smem_ptr_flag_bits<(int)16>, cute::Layout<cute::tuple<cute::tuple<cute::C<(int)8>, cute::C<(int)8>>, cute::tuple<cute::C<(int)64>, cute::C<(int)2>>, cute::tuple<cute::C<(int)1>, cute::C<(int)1>>, cute::tuple<cute::C<(int)1>, cute::C<(int)2>>, cute::tuple<cute::C<(int)1>, cute::C<(int)3>>>, cute::tuple<cute::tuple<cute::C<(int)64>, cute::C<(int)512>>, cute::tuple<cute::C<(int)1>, cute::C<(int)4096>>, cute::tuple<cute::C<(int)0>, cute::C<(int)0>>, cute::tuple<cute::C<(int)0>, cute::C<(int)8192>>, cute::tuple<cute::C<(int)0>, cute::C<(int)16384>>>>>, cute::ComposedLayout<cute::Swizzle<(int)3, (int)4, (int)3>, cute::smem_ptr_flag_bits<(int)32>, cute::Layout<cute::tuple<cute::tuple<cute::C<(int)32>, cute::C<(int)2>>, cute::tuple<cute::C<(int)8>, cute::C<(int)8>>, cute::tuple<cute::C<(int)1>, cute::C<(int)1>>>, cute::tuple<cute::tuple<cute::C<(int)1>, cute::C<(int)256>>, cute::tuple<cute::C<(int)32>, cute::C<(int)512>>, cute::tuple<cute::C<(int)0>, cute::C<(int)0>>>>>, (int)4, (int)1, (int)14>(T5, T6, T7, T8, int, int, int, float, cutlass::FastDivmod, cutlass::FastDivmod, const float *, const T1 *, float *, int)` · grid 128 × 1 × 1 · block 256 × 1 × 1 | 1.00 | 0.017 |
| `route_kernel` · `void ubiq::router_warp::route_kernel<(int)512, (int)12, (int)2, ubiq::router_warp::SplitOutput<int>>(const float *, const float *, T4, float *, int, int, long, long, float)` · grid 512 × 1 × 1 · block 64 × 1 × 1 | 1.00 | 0.005 |

#### 路由包写入 · 0.003 ms

| Kernel | 调用/卡/步 | 累计 ms/卡/步 |
| --- | --- | --- |
| `unrolled_elementwise_kernel` · `void at::native::unrolled_elementwise_kernel<at::native::direct_copy_kernel_cuda(at::TensorIteratorBase &)::[lambda() (instance 3)]::operator ()() const::[lambda() (instance 4)]::operator ()() const::[lambda(long) (instance 1)], std::array<char *, (unsigned long)2>, (int)4, TrivialOffsetCalculator<(int)1, unsigned int>, TrivialOffsetCalculator<(int)1, unsigned int>, at::native::memory::LoadWithCast<(int)1>, at::native::memory::StoreWithCast<(int)1>>(int, T1, T2, T4, T5, T6, T7)` · grid 24 × 1 × 1 · block 128 × 1 × 1 | 1.00 | 0.003 |

#### 融合前投影 · 0.066 ms

| Kernel | 调用/卡/步 | 累计 ms/卡/步 |
| --- | --- | --- |
| `nvjet_tst_256x128_64x4_1x2_h_bz_coopA_TNT` · grid 2 × 66 × 1 · block 384 × 1 × 1 | 1.00 | 0.066 |

#### 共享 SiTU 与 latent 写入 · 0.015 ms

| Kernel | 调用/卡/步 | 累计 ms/卡/步 |
| --- | --- | --- |
| `_pack_latent_and_shared` · grid 1,024 × 18 × 1 · block 128 × 1 × 1 | 1.00 | 0.015 |

#### Routed BF16 MegaMoE · 0.774 ms

| Kernel | 调用/卡/步 | 累计 ms/卡/步 |
| --- | --- | --- |
| `sm90_bf16_mega_moe_l1_impl` · `void deep_gemm::sm90_bf16_mega_moe_l1_impl<(unsigned int)1024, (unsigned int)1536, (unsigned int)1536, (unsigned int)512, (unsigned int)12, (unsigned int)64, (unsigned int)64, (unsigned int)128, (unsigned int)128, (unsigned int)110592, (unsigned int)0, (unsigned int)0, (unsigned int)3, (unsigned int)64, (unsigned int)64, (unsigned int)128, (unsigned int)132, (unsigned int)8, (float)inf, (bool)0, (bool)0, (bool)0, (bool)1, (float)10.0, (float)10.0, (bool)0>(void *, int *, unsigned int, deep_gemm::layout::SymBuffer<T18>, CUtensorMap_st, CUtensorMap_st, CUtensorMap_st, const float *, CUtensorMap_st, CUtensorMap_st, CUtensorMap_st, CUtensorMap_st, const float *)` · grid 132 × 1 × 1 · block 256 × 1 × 1 | 1.00 | 0.531 |
| `sm90_bf16_mega_moe_l2_impl` · `void deep_gemm::sm90_bf16_mega_moe_l2_impl<(unsigned int)1024, (unsigned int)1536, (unsigned int)1536, (unsigned int)512, (unsigned int)12, (unsigned int)64, (unsigned int)64, (unsigned int)128, (unsigned int)128, (unsigned int)110592, (unsigned int)0, (unsigned int)0, (unsigned int)3, (unsigned int)64, (unsigned int)64, (unsigned int)128, (unsigned int)132, (unsigned int)8, (float)inf, (bool)0, (bool)0, (bool)0, (bool)1, (float)10.0, (float)10.0, (bool)0, (bool)0, (bool)0>(void *, int *, unsigned int, deep_gemm::layout::SymBuffer<T18>, CUtensorMap_st, CUtensorMap_st, CUtensorMap_st, const float *, CUtensorMap_st, CUtensorMap_st, CUtensorMap_st, CUtensorMap_st, const float *)` · grid 132 × 1 × 1 · block 256 × 1 × 1 | 1.00 | 0.244 |

#### 融合回投影 · 0.043 ms

| Kernel | 调用/卡/步 | 累计 ms/卡/步 |
| --- | --- | --- |
| `nvjet_tst_192x128_64x5_1x2_h_bz_coopB_TNT` · grid 2 × 64 × 1 · block 384 × 1 × 1 | 1.00 | 0.038 |
| `elementwise_kernel` · `void at::native::elementwise_kernel<(int)128, (int)4, void at::native::gpu_kernel_impl_nocast<at::native::direct_copy_kernel_cuda(at::TensorIteratorBase &)::[lambda() (instance 3)]::operator ()() const::[lambda() (instance 12)]::operator ()() const::[lambda(c10::BFloat16) (instance 1)]>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3)` · grid 3,072 × 1 × 1 · block 128 × 1 × 1 | 1.00 | 0.005 |

### L08 · ISA 复用选块 + MoE

该层 kernel 累计 **2.711 ms/卡/步**，有效 144.7 TFLOP/s/卡。

- **输入 RMSNorm** · 0.037 ms
- **Attention** · 1.678 ms
- **Attention 后 RMSNorm** · 0.045 ms
- **FFN 前 RMSNorm** · 0.007 ms
- **Router (FP32)** · 0.022 ms
- **路由包写入** · 0.003 ms
- **融合前投影** · 0.066 ms
- **共享 SiTU 与 latent 写入** · 0.015 ms
- **Routed BF16 MegaMoE** · 0.768 ms
- **融合回投影** · 0.043 ms

#### 输入 RMSNorm · 0.037 ms

| Kernel | 调用/卡/步 | 累计 ms/卡/步 |
| --- | --- | --- |
| `elementwise_kernel` · `void at::native::elementwise_kernel<(int)128, (int)2, void at::native::gpu_kernel_impl_nocast<at::native::BinaryFunctor<float, float, float, at::native::binary_internal::MulFunctor<float>>>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3)` · grid 12,288 × 1 × 1 · block 128 × 1 × 1 | 2.00 | 0.018 |
| `reduce_kernel` · `void at::native::reduce_kernel<(int)512, (int)1, at::native::ReduceOp<float, at::native::MeanOps<float, float, float, float>, unsigned int, float, (int)4, (int)4>>(T3)` · grid 64 × 1 × 1 · block 32 × 16 × 1 | 1.00 | 0.008 |
| `vectorized_elementwise_kernel` · `void at::native::vectorized_elementwise_kernel<(int)4, void at::native::<unnamed>::pow_tensor_scalar_kernel_impl<float, float>(at::TensorIteratorBase &, T2)::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>>(int, T2, T3)` · grid 3,072 × 1 × 1 · block 128 × 1 × 1 | 1.00 | 0.005 |
| `unrolled_elementwise_kernel` · `void at::native::unrolled_elementwise_kernel<at::native::direct_copy_kernel_cuda(at::TensorIteratorBase &)::[lambda() (instance 3)]::operator ()() const::[lambda() (instance 7)]::operator ()() const::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>, (int)4, TrivialOffsetCalculator<(int)1, unsigned int>, TrivialOffsetCalculator<(int)1, unsigned int>, at::native::memory::LoadWithCast<(int)1>, at::native::memory::StoreWithCast<(int)1>>(int, T1, T2, T4, T5, T6, T7)` · grid 6 × 1 × 1 · block 128 × 1 × 1 | 1.00 | 0.003 |
| `vectorized_elementwise_kernel` · `void at::native::vectorized_elementwise_kernel<(int)4, at::native::CUDAFunctorOnSelf_add<float>, std::array<char *, (unsigned long)2>>(int, T2, T3)` · grid 1 × 1 × 1 · block 128 × 1 × 1 | 1.00 | 0.001 |
| `vectorized_elementwise_kernel` · `void at::native::vectorized_elementwise_kernel<(int)4, at::native::rsqrt_kernel_cuda(at::TensorIteratorBase &)::[lambda() (instance 2)]::operator ()() const::[lambda() (instance 2)]::operator ()() const::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>>(int, T2, T3)` · grid 1 × 1 × 1 · block 128 × 1 × 1 | 1.00 | 0.001 |

#### Attention · 1.678 ms

| Kernel | 调用/卡/步 | 累计 ms/卡/步 |
| --- | --- | --- |
| `sparse_gqa_paged_packed_partial_sm90_kernel` · grid 8,192 × 1 × 1 · block 384 × 1 × 1 | 1.00 | 1.040 |
| `ncclDevKernel_AllGather_RING_LL` · `ncclDevKernel_AllGather_RING_LL(ncclDevKernelArgsStorage<(unsigned long)4096>)` · grid 24 × 1 × 1 · block 544 × 1 × 1 | 1.00 | 0.157 |
| `ncclDevKernel_ReduceScatter_Sum_bf16_RING_LL` · `ncclDevKernel_ReduceScatter_Sum_bf16_RING_LL(ncclDevKernelArgsStorage<(unsigned long)4096>)` · grid 24 × 1 × 1 · block 544 × 1 × 1 | 1.00 | 0.154 |
| `nvjet_tst_256x128_64x4_1x2_h_bz_coopA_TNT` · grid 2 × 66 × 1 · block 384 × 1 × 1 | 2.00 | 0.120 |
| `elementwise_kernel` · `void at::native::elementwise_kernel<(int)128, (int)2, void at::native::gpu_kernel_impl_nocast<at::native::BinaryFunctor<float, float, float, at::native::binary_internal::MulFunctor<float>>>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3)` · grid 24,576 × 1 × 1 · block 128 × 1 × 1 | 2.00 | 0.039 |
| `_apply_sink_key_kernel` · grid 12,288 × 1 × 1 · block 128 × 1 × 1 | 1.00 | 0.030 |
| `elementwise_kernel` · `void at::native::elementwise_kernel<(int)128, (int)4, void at::native::gpu_kernel_impl<at::native::direct_copy_kernel_cuda(at::TensorIteratorBase &)::[lambda() (instance 3)]::operator ()() const::[lambda() (instance 7)]::operator ()() const::[lambda(float) (instance 1)]>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3)` · grid 12,288 × 1 × 1 · block 128 × 1 × 1 | 1.00 | 0.024 |
| `elementwise_kernel` · `void at::native::elementwise_kernel<(int)128, (int)4, void at::native::gpu_kernel_impl_nocast<at::native::<unnamed>::where_kernel_impl(at::TensorIterator &)::[lambda() (instance 1)]::operator ()() const::[lambda() (instance 3)]::operator ()() const::[lambda(bool, c10::BFloat16, c10::BFloat16) (instance 1)]>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3)` · grid 12,288 × 1 × 1 · block 128 × 1 × 1 | 1.00 | 0.016 |
| `reduce_kernel` · `void at::native::reduce_kernel<(int)512, (int)1, at::native::ReduceOp<float, at::native::MeanOps<float, float, float, float>, unsigned int, float, (int)4, (int)4>>(T3)` · grid 3,072 × 1 × 1 · block 32 × 16 × 1 | 1.00 | 0.014 |
| `reshape_and_cache_flash_kernel` · `void vllm::reshape_and_cache_flash_kernel<__nv_bfloat16, __nv_bfloat16, (vllm::Fp8KVCacheDataType)0>(const T1 *, const T1 *, T2 *, T2 *, const long *, long, long, long, long, long, int, int, int, const float *, const float *, int)` · grid 8,192 × 1 × 1 · block 128 × 1 × 1 | 1.00 | 0.012 |
| `vectorized_elementwise_kernel` · `void at::native::vectorized_elementwise_kernel<(int)4, void at::native::<unnamed>::pow_tensor_scalar_kernel_impl<float, float>(at::TensorIteratorBase &, T2)::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>>(int, T2, T3)` · grid 6,144 × 1 × 1 · block 128 × 1 × 1 | 1.00 | 0.011 |
| `vectorized_elementwise_kernel` · `void at::native::vectorized_elementwise_kernel<(int)8, at::native::bfloat16_copy_kernel_cuda(at::TensorIteratorBase &)::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>>(int, T2, T3)` · grid 6,144 × 1 × 1 · block 128 × 1 × 1 | 1.00 | 0.010 |
| `vectorized_elementwise_kernel` · `void at::native::vectorized_elementwise_kernel<(int)8, at::native::FillFunctor<c10::BFloat16>, std::array<char *, (unsigned long)1>>(int, T2, T3)` · grid 6,144 × 1 × 1 · block 128 × 1 × 1 | 2.00 | 0.009 |
| `elementwise_kernel` · `void at::native::elementwise_kernel<(int)128, (int)2, void at::native::gpu_kernel_impl_nocast<at::native::BinaryFunctor<float, float, float, at::native::binary_internal::MulFunctor<float>>>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3)` · grid 4,096 × 1 × 1 · block 128 × 1 × 1 | 2.00 | 0.008 |
| `elementwise_kernel` · `void at::native::elementwise_kernel<(int)128, (int)4, void at::native::gpu_kernel_impl<at::native::direct_copy_kernel_cuda(at::TensorIteratorBase &)::[lambda() (instance 3)]::operator ()() const::[lambda() (instance 7)]::operator ()() const::[lambda(float) (instance 1)]>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3)` · grid 2,048 × 1 × 1 · block 128 × 1 × 1 | 1.00 | 0.006 |
| `elementwise_kernel` · `void at::native::elementwise_kernel<(int)128, (int)4, void at::native::gpu_kernel_impl_nocast<at::native::direct_copy_kernel_cuda(at::TensorIteratorBase &)::[lambda() (instance 3)]::operator ()() const::[lambda() (instance 12)]::operator ()() const::[lambda(c10::BFloat16) (instance 1)]>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3)` · grid 2,048 × 1 × 1 · block 128 × 1 × 1 | 1.00 | 0.004 |

#### Attention 后 RMSNorm · 0.045 ms

| Kernel | 调用/卡/步 | 累计 ms/卡/步 |
| --- | --- | --- |
| `elementwise_kernel` · `void at::native::elementwise_kernel<(int)128, (int)2, void at::native::gpu_kernel_impl_nocast<at::native::BinaryFunctor<float, float, float, at::native::binary_internal::MulFunctor<float>>>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3)` · grid 12,288 × 1 × 1 · block 128 × 1 × 1 | 2.00 | 0.018 |
| `unrolled_elementwise_kernel` · `void at::native::unrolled_elementwise_kernel<at::native::direct_copy_kernel_cuda(at::TensorIteratorBase &)::[lambda() (instance 3)]::operator ()() const::[lambda() (instance 7)]::operator ()() const::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>, (int)4, TrivialOffsetCalculator<(int)1, unsigned int>, TrivialOffsetCalculator<(int)1, unsigned int>, at::native::memory::LoadWithCast<(int)1>, at::native::memory::StoreWithCast<(int)1>>(int, T1, T2, T4, T5, T6, T7)` · grid 6,144 × 1 × 1 · block 128 × 1 × 1 | 1.00 | 0.008 |
| `reduce_kernel` · `void at::native::reduce_kernel<(int)512, (int)1, at::native::ReduceOp<float, at::native::MeanOps<float, float, float, float>, unsigned int, float, (int)4, (int)4>>(T3)` · grid 64 × 1 × 1 · block 32 × 16 × 1 | 1.00 | 0.008 |
| `vectorized_elementwise_kernel` · `void at::native::vectorized_elementwise_kernel<(int)4, void at::native::<unnamed>::pow_tensor_scalar_kernel_impl<float, float>(at::TensorIteratorBase &, T2)::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>>(int, T2, T3)` · grid 3,072 × 1 × 1 · block 128 × 1 × 1 | 1.00 | 0.005 |
| `unrolled_elementwise_kernel` · `void at::native::unrolled_elementwise_kernel<at::native::direct_copy_kernel_cuda(at::TensorIteratorBase &)::[lambda() (instance 3)]::operator ()() const::[lambda() (instance 7)]::operator ()() const::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>, (int)4, TrivialOffsetCalculator<(int)1, unsigned int>, TrivialOffsetCalculator<(int)1, unsigned int>, at::native::memory::LoadWithCast<(int)1>, at::native::memory::StoreWithCast<(int)1>>(int, T1, T2, T4, T5, T6, T7)` · grid 6 × 1 × 1 · block 128 × 1 × 1 | 1.00 | 0.003 |
| `vectorized_elementwise_kernel` · `void at::native::vectorized_elementwise_kernel<(int)4, at::native::CUDAFunctorOnSelf_add<float>, std::array<char *, (unsigned long)2>>(int, T2, T3)` · grid 1 × 1 × 1 · block 128 × 1 × 1 | 1.00 | 0.001 |
| `vectorized_elementwise_kernel` · `void at::native::vectorized_elementwise_kernel<(int)4, at::native::rsqrt_kernel_cuda(at::TensorIteratorBase &)::[lambda() (instance 2)]::operator ()() const::[lambda() (instance 2)]::operator ()() const::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>>(int, T2, T3)` · grid 1 × 1 × 1 · block 128 × 1 × 1 | 1.00 | 0.001 |

#### FFN 前 RMSNorm · 0.007 ms

| Kernel | 调用/卡/步 | 累计 ms/卡/步 |
| --- | --- | --- |
| `dual_rms_kernel` · `void ubiq::rmsnorm::<unnamed>::dual_rms_kernel<(int)3072, (int)256, (bool)1, (bool)1, (bool)0, float, __nv_bfloat16>(const T6 *, const T7 *, float *, __nv_bfloat16 *, float, bool, int)` · grid 1,024 × 1 × 1 · block 256 × 1 × 1 | 1.00 | 0.007 |

#### Router (FP32) · 0.022 ms

| Kernel | 调用/卡/步 | 累计 ms/卡/步 |
| --- | --- | --- |
| `gemm_bf16xfp32_kernel` · `void ubiq::router_gemm::kernels::gemm_bf16xfp32_kernel<cutlass::bfloat16_t, float, float, cute::TiledMMA<cute::MMA_Atom<cute::SM90::GMMA::MMA_64x64x16_F32BF16BF16_SS<(cute::SM90::GMMA::Major)0, (cute::SM90::GMMA::Major)0, (cute::SM90::GMMA::ScaleIn)1, (cute::SM90::GMMA::ScaleIn)1>>, cute::Layout<cute::tuple<cute::C<(int)1>, cute::C<(int)1>, cute::C<(int)1>>, cute::tuple<cute::C<(int)0>, cute::C<(int)0>, cute::C<(int)0>>>, cute::tuple<cute::Underscore, cute::Underscore, cute::Underscore>>, cute::TiledCopy<cute::Copy_Atom<cute::Copy_Traits<cute::SM90_TMA_LOAD, cute::C<(int)65536>, cute::AuxTmaParams<cute::tuple<cute::ScaledBasis<cute::C<(int)1>, (int)1>, cute::ScaledBasis<cute::C<(int)1>, (int)0>>, const cute::Layout<cute::tuple<cute::C<(int)64>, cute::C<(int)64>>, cute::tuple<cute::ScaledBasis<cute::C<(int)1>, (int)1>, cute::ScaledBasis<cute::C<(int)1>, (int)0>>> &, const cute::Swizzle<(int)3, (int)4, (int)3> &>>, cutlass::bfloat16_t>, cute::Layout<cute::tuple<cute::C<(int)1>, cute::tuple<cute::tuple<cute::tuple<cute::C<(int)64>, cute::C<(int)64>>, cute::C<(int)2>>>>, cute::tuple<cute::C<(int)0>, cute::tuple<cute::tuple<cute::tuple<cute::C<(int)64>, cute::C<(int)1>>, cute::C<(int)4096>>>>>, cute::tuple<cute::C<(int)64>, cute::C<(int)128>>>, cute::TiledCopy<cute::Copy_Atom<cute::Copy_Traits<cute::SM90_TMA_LOAD, cute::C<(int)65536>, cute::AuxTmaParams<cute::tuple<cute::ScaledBasis<cute::C<(int)1>, (int)1>, cute::ScaledBasis<cute::C<(int)1>, (int)0>>, const cute::Layout<cute::tuple<cute::C<(int)64>, cute::C<(int)64>>, cute::tuple<cute::ScaledBasis<cute::C<(int)1>, (int)1>, cute::ScaledBasis<cute::C<(int)1>, (int)0>>> &, const cute::Swizzle<(int)3, (int)4, (int)3> &>>, cutlass::bfloat16_t>, cute::Layout<cute::tuple<cute::C<(int)1>, cute::tuple<cute::tuple<cute::tuple<cute::C<(int)64>, cute::C<(int)64>>, cute::C<(int)2>>>>, cute::tuple<cute::C<(int)0>, cute::tuple<cute::tuple<cute::tuple<cute::C<(int)64>, cute::C<(int)1>>, cute::C<(int)4096>>>>>, cute::tuple<cute::C<(int)64>, cute::C<(int)128>>>, cute::TiledCopy<cute::Copy_Atom<cute::Copy_Traits<cute::SM90_TMA_LOAD, cute::C<(int)65536>, cute::AuxTmaParams<cute::tuple<cute::ScaledBasis<cute::C<(int)1>, (int)1>, cute::ScaledBasis<cute::C<(int)1>, (int)0>>, const cute::Layout<cute::tuple<cute::C<(int)64>, cute::C<(int)64>>, cute::tuple<cute::ScaledBasis<cute::C<(int)1>, (int)1>, cute::ScaledBasis<cute::C<(int)1>, (int)0>>> &, const cute::Swizzle<(int)3, (int)4, (int)3> &>>, cutlass::bfloat16_t>, cute::Layout<cute::tuple<cute::C<(int)1>, cute::tuple<cute::tuple<cute::tuple<cute::C<(int)64>, cute::C<(int)64>>, cute::C<(int)2>>>>, cute::tuple<cute::C<(int)0>, cute::tuple<cute::tuple<cute::tuple<cute::C<(int)64>, cute::C<(int)1>>, cute::C<(int)4096>>>>>, cute::tuple<cute::C<(int)64>, cute::C<(int)128>>>, cute::TiledCopy<cute::Copy_Atom<cute::Copy_Traits<cute::SM90_TMA_STORE, cute::C<(int)8192>, cute::AuxTmaParams<cute::tuple<cute::ScaledBasis<cute::C<(int)1>, (int)0>, cute::ScaledBasis<cute::C<(int)1>, (int)1>, cute::ScaledBasis<cute::C<(int)1>, (int)2>>, const cute::Layout<cute::tuple<cute::C<(int)32>, cute::C<(int)8>, cute::C<(int)1>>, cute::tuple<cute::ScaledBasis<cute::C<(int)1>, (int)0>, cute::ScaledBasis<cute::C<(int)1>, (int)1>, cute::ScaledBasis<cute::C<(int)1>, (int)2>>> &, const cute::Swizzle<(int)3, (int)4, (int)3> &>>, float>, cute::Layout<cute::tuple<cute::C<(int)1>, cute::tuple<cute::tuple<cute::tuple<cute::C<(int)32>, cute::C<(int)8>>, cute::tuple<cute::C<(int)2>, cute::C<(int)8>>>>>, cute::tuple<cute::C<(int)0>, cute::tuple<cute::tuple<cute::tuple<cute::C<(int)1>, cute::C<(int)64>>, cute::tuple<cute::C<(int)32>, cute::C<(int)512>>>>>>, cute::tuple<cute::C<(int)64>, cute::C<(int)64>>>, (int)64, (int)64, (int)128, (int)3, (int)1, cute::ComposedLayout<cute::Swizzle<(int)3, (int)4, (int)3>, cute::smem_ptr_flag_bits<(int)16>, cute::Layout<cute::tuple<cute::tuple<cute::C<(int)8>, cute::C<(int)8>>, cute::tuple<cute::C<(int)64>, cute::C<(int)2>>, cute::tuple<cute::C<(int)1>, cute::C<(int)3>>>, cute::tuple<cute::tuple<cute::C<(int)64>, cute::C<(int)512>>, cute::tuple<cute::C<(int)1>, cute::C<(int)4096>>, cute::tuple<cute::C<(int)0>, cute::C<(int)8192>>>>>, cute::ComposedLayout<cute::Swizzle<(int)3, (int)4, (int)3>, cute::smem_ptr_flag_bits<(int)16>, cute::Layout<cute::tuple<cute::tuple<cute::C<(int)8>, cute::C<(int)8>>, cute::tuple<cute::C<(int)64>, cute::C<(int)2>>, cute::tuple<cute::C<(int)1>, cute::C<(int)1>>, cute::tuple<cute::C<(int)1>, cute::C<(int)2>>, cute::tuple<cute::C<(int)1>, cute::C<(int)3>>>, cute::tuple<cute::tuple<cute::C<(int)64>, cute::C<(int)512>>, cute::tuple<cute::C<(int)1>, cute::C<(int)4096>>, cute::tuple<cute::C<(int)0>, cute::C<(int)0>>, cute::tuple<cute::C<(int)0>, cute::C<(int)8192>>, cute::tuple<cute::C<(int)0>, cute::C<(int)16384>>>>>, cute::ComposedLayout<cute::Swizzle<(int)3, (int)4, (int)3>, cute::smem_ptr_flag_bits<(int)32>, cute::Layout<cute::tuple<cute::tuple<cute::C<(int)32>, cute::C<(int)2>>, cute::tuple<cute::C<(int)8>, cute::C<(int)8>>, cute::tuple<cute::C<(int)1>, cute::C<(int)1>>>, cute::tuple<cute::tuple<cute::C<(int)1>, cute::C<(int)256>>, cute::tuple<cute::C<(int)32>, cute::C<(int)512>>, cute::tuple<cute::C<(int)0>, cute::C<(int)0>>>>>, (int)4, (int)1, (int)14>(T5, T6, T7, T8, int, int, int, float, cutlass::FastDivmod, cutlass::FastDivmod, const float *, const T1 *, float *, int)` · grid 128 × 1 × 1 · block 256 × 1 × 1 | 1.00 | 0.017 |
| `route_kernel` · `void ubiq::router_warp::route_kernel<(int)512, (int)12, (int)2, ubiq::router_warp::SplitOutput<int>>(const float *, const float *, T4, float *, int, int, long, long, float)` · grid 512 × 1 × 1 · block 64 × 1 × 1 | 1.00 | 0.005 |

#### 路由包写入 · 0.003 ms

| Kernel | 调用/卡/步 | 累计 ms/卡/步 |
| --- | --- | --- |
| `unrolled_elementwise_kernel` · `void at::native::unrolled_elementwise_kernel<at::native::direct_copy_kernel_cuda(at::TensorIteratorBase &)::[lambda() (instance 3)]::operator ()() const::[lambda() (instance 4)]::operator ()() const::[lambda(long) (instance 1)], std::array<char *, (unsigned long)2>, (int)4, TrivialOffsetCalculator<(int)1, unsigned int>, TrivialOffsetCalculator<(int)1, unsigned int>, at::native::memory::LoadWithCast<(int)1>, at::native::memory::StoreWithCast<(int)1>>(int, T1, T2, T4, T5, T6, T7)` · grid 24 × 1 × 1 · block 128 × 1 × 1 | 1.00 | 0.003 |

#### 融合前投影 · 0.066 ms

| Kernel | 调用/卡/步 | 累计 ms/卡/步 |
| --- | --- | --- |
| `nvjet_tst_256x128_64x4_1x2_h_bz_coopA_TNT` · grid 2 × 66 × 1 · block 384 × 1 × 1 | 1.00 | 0.066 |

#### 共享 SiTU 与 latent 写入 · 0.015 ms

| Kernel | 调用/卡/步 | 累计 ms/卡/步 |
| --- | --- | --- |
| `_pack_latent_and_shared` · grid 1,024 × 18 × 1 · block 128 × 1 × 1 | 1.00 | 0.015 |

#### Routed BF16 MegaMoE · 0.768 ms

| Kernel | 调用/卡/步 | 累计 ms/卡/步 |
| --- | --- | --- |
| `sm90_bf16_mega_moe_l1_impl` · `void deep_gemm::sm90_bf16_mega_moe_l1_impl<(unsigned int)1024, (unsigned int)1536, (unsigned int)1536, (unsigned int)512, (unsigned int)12, (unsigned int)64, (unsigned int)64, (unsigned int)128, (unsigned int)128, (unsigned int)110592, (unsigned int)0, (unsigned int)0, (unsigned int)3, (unsigned int)64, (unsigned int)64, (unsigned int)128, (unsigned int)132, (unsigned int)8, (float)inf, (bool)0, (bool)0, (bool)0, (bool)1, (float)10.0, (float)10.0, (bool)0>(void *, int *, unsigned int, deep_gemm::layout::SymBuffer<T18>, CUtensorMap_st, CUtensorMap_st, CUtensorMap_st, const float *, CUtensorMap_st, CUtensorMap_st, CUtensorMap_st, CUtensorMap_st, const float *)` · grid 132 × 1 × 1 · block 256 × 1 × 1 | 1.00 | 0.529 |
| `sm90_bf16_mega_moe_l2_impl` · `void deep_gemm::sm90_bf16_mega_moe_l2_impl<(unsigned int)1024, (unsigned int)1536, (unsigned int)1536, (unsigned int)512, (unsigned int)12, (unsigned int)64, (unsigned int)64, (unsigned int)128, (unsigned int)128, (unsigned int)110592, (unsigned int)0, (unsigned int)0, (unsigned int)3, (unsigned int)64, (unsigned int)64, (unsigned int)128, (unsigned int)132, (unsigned int)8, (float)inf, (bool)0, (bool)0, (bool)0, (bool)1, (float)10.0, (float)10.0, (bool)0, (bool)0, (bool)0>(void *, int *, unsigned int, deep_gemm::layout::SymBuffer<T18>, CUtensorMap_st, CUtensorMap_st, CUtensorMap_st, const float *, CUtensorMap_st, CUtensorMap_st, CUtensorMap_st, CUtensorMap_st, const float *)` · grid 132 × 1 × 1 · block 256 × 1 × 1 | 1.00 | 0.238 |

#### 融合回投影 · 0.043 ms

| Kernel | 调用/卡/步 | 累计 ms/卡/步 |
| --- | --- | --- |
| `nvjet_tst_192x128_64x5_1x2_h_bz_coopB_TNT` · grid 2 × 64 × 1 · block 384 × 1 × 1 | 1.00 | 0.038 |
| `elementwise_kernel` · `void at::native::elementwise_kernel<(int)128, (int)4, void at::native::gpu_kernel_impl_nocast<at::native::direct_copy_kernel_cuda(at::TensorIteratorBase &)::[lambda() (instance 3)]::operator ()() const::[lambda() (instance 12)]::operator ()() const::[lambda(c10::BFloat16) (instance 1)]>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3)` · grid 3,072 × 1 × 1 · block 128 × 1 × 1 | 1.00 | 0.005 |

### Routed MegaMoE L1/L2

| 核 | 调用/卡/步 | 累计 ms/卡/步 |
| --- | --- | --- |
| `sm90_bf16_mega_moe_l1_impl` | 87 | 46.108 |
| `sm90_bf16_mega_moe_l2_impl` | 87 | 21.738 |

Routed SiTU 在 MegaMoE L1 epilogue 内执行。L1 和 L2 在 87 个 MoE 层中每层每卡每轮各启动一次。共享专家 SiTU 和 latent 写入由 `_pack_latent_and_shared` 执行。独立 `situ_and_mul_kernel` 的 24 次 launch 均来自首层 Dense FFN。

## 全采集 Kernel 热点

三轮采集中，按 CUDA launch 关联到 worker step 范围的 134,784 条 GPU kernel 记录按完整签名聚合。表中列出累计时间最高的 30 种签名，占比以范围内全部 kernel 的累计时间（4.361 GPU·s）为分母。表中保留完整 CUDA 签名。计算归属按 launch 所在的 NVTX 范围判定。

| Kernel / 特化 | 模型中的计算 | 次数 | 累计 · GPU·s | ms/卡/步 | 占全部 kernel 时间 |
| --- | --- | --- | --- | --- | --- |
| `sm90_bf16_mega_moe_l1_impl` · `void deep_gemm::sm90_bf16_mega_moe_l1_impl<(unsigned int)1024, (unsigned int)1536, (unsigned int)1536, (unsigned int)512, (unsigned int)12, (unsigned int)64, (unsigned int)64, (unsigned int)128, (unsigned int)128, (unsigned int)110592, (unsigned int)0, (unsigned int)0, (unsigned int)3, (unsigned int)64, (unsigned int)64, (unsigned int)128, (unsigned int)132, (unsigned int)8, (float)inf, (bool)0, (bool)0, (bool)0, (bool)1, (float)10.0, (float)10.0, (bool)0>(void *, int *, unsigned int, deep_gemm::layout::SymBuffer<T18>, CUtensorMap_st, CUtensorMap_st, CUtensorMap_st, const float *, CUtensorMap_st, CUtensorMap_st, CUtensorMap_st, CUtensorMap_st, const float *)` | BF16 MegaMoE 与 latent fusion 100.0% | 2,088 | 1.107 | 46.108 | 25.4% |
| `sparse_gqa_paged_packed_partial_sm90_kernel` | Attention 100.0% | 552 | 0.574 | 23.916 | 13.2% |
| `sm90_bf16_mega_moe_l2_impl` · `void deep_gemm::sm90_bf16_mega_moe_l2_impl<(unsigned int)1024, (unsigned int)1536, (unsigned int)1536, (unsigned int)512, (unsigned int)12, (unsigned int)64, (unsigned int)64, (unsigned int)128, (unsigned int)128, (unsigned int)110592, (unsigned int)0, (unsigned int)0, (unsigned int)3, (unsigned int)64, (unsigned int)64, (unsigned int)128, (unsigned int)132, (unsigned int)8, (float)inf, (bool)0, (bool)0, (bool)0, (bool)1, (float)10.0, (float)10.0, (bool)0, (bool)0, (bool)0>(void *, int *, unsigned int, deep_gemm::layout::SymBuffer<T18>, CUtensorMap_st, CUtensorMap_st, CUtensorMap_st, const float *, CUtensorMap_st, CUtensorMap_st, CUtensorMap_st, CUtensorMap_st, const float *)` | BF16 MegaMoE 与 latent fusion 100.0% | 2,088 | 0.522 | 21.738 | 12.0% |
| `nvjet_tst_256x128_64x4_1x2_h_bz_coopA_TNT` | Attention 61.2%、BF16 MegaMoE 与 latent fusion 35.7%、Dense FFN 1.9%、Embedding 1.2% | 6,096 | 0.382 | 15.906 | 8.8% |
| `ncclDevKernel_AllGather_RING_LL` · `ncclDevKernel_AllGather_RING_LL(ncclDevKernelArgsStorage<(unsigned long)4096>)` | TP AllGather 99.9%、LM head 0.1% | 2,184 | 0.343 | 14.294 | 7.9% |
| `ncclDevKernel_ReduceScatter_Sum_bf16_RING_LL` · `ncclDevKernel_ReduceScatter_Sum_bf16_RING_LL(ncclDevKernelArgsStorage<(unsigned long)4096>)` | 输出投影 / ReduceScatter 100.0% | 2,136 | 0.336 | 14.019 | 7.7% |
| `elementwise_kernel` · `void at::native::elementwise_kernel<(int)128, (int)2, void at::native::gpu_kernel_impl_nocast<at::native::BinaryFunctor<float, float, float, at::native::binary_internal::MulFunctor<float>>>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3)` | Attention 54.7%、输入 RMSNorm 21.4%、Attention 后 RMSNorm 21.4%、Final RMSNorm 2.0%、FFN 后 RMSNorm 0.2%、FFN 前 RMSNorm 0.2% | 17,040 | 0.181 | 7.523 | 4.1% |
| `nvjet_tst_192x128_64x5_1x2_h_bz_coopB_TNT` | BF16 MegaMoE 与 latent fusion 100.0% | 2,088 | 0.080 | 3.336 | 1.8% |
| `reduce_kernel` · `void at::native::reduce_kernel<(int)512, (int)1, at::native::ReduceOp<float, at::native::MeanOps<float, float, float, float>, unsigned int, float, (int)4, (int)4>>(T3)` | Attention 50.8%、输入 RMSNorm 24.1%、Attention 后 RMSNorm 23.6%、Final RMSNorm 1.0%、FFN 后 RMSNorm 0.3%、FFN 前 RMSNorm 0.3% | 8,520 | 0.072 | 2.997 | 1.6% |
| `device_kernel` · `void cutlass::device_kernel<flash::enable_sm90_or_later<flash::FlashAttnFwdSm90<flash::CollectiveMainloopFwdSm90<(int)2, cute::tuple<cute::C<(int)1>, cute::C<(int)1>, cute::C<(int)1>>, cute::tuple<cute::C<(int)128>, cute::C<(int)128>, cute::C<(int)128>>, (int)128, cutlass::bfloat16_t, float, cutlass::arch::Sm90, (bool)0, (bool)1, (bool)0, (bool)1, (bool)1, (bool)0, (bool)0, (bool)1, (bool)1, (bool)1, (bool)0, (bool)0, cutlass::bfloat16_t, (int)1>, flash::CollectiveEpilogueFwd<cute::tuple<cute::C<(int)128>, cute::C<(int)128>, cute::C<(int)128>>, cute::tuple<cute::C<(int)1>, cute::C<(int)1>, cute::C<(int)1>>, cutlass::bfloat16_t, cutlass::arch::Sm90, (int)256, (bool)1, (bool)1, (bool)0, (bool)0, (int)1>, flash::VarlenDynamicPersistentTileScheduler<(int)128, (int)128, (int)256, (int)128, (bool)0, (bool)1, (bool)1, (bool)1, (bool)0, (bool)1>>>>(T1::Params)` | Attention 100.0% | 1,560 | 0.070 | 2.921 | 1.6% |
| `elementwise_kernel` · `void at::native::elementwise_kernel<(int)128, (int)4, void at::native::gpu_kernel_impl<at::native::direct_copy_kernel_cuda(at::TensorIteratorBase &)::[lambda() (instance 3)]::operator ()() const::[lambda() (instance 7)]::operator ()() const::[lambda(float) (instance 1)]>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3)` | Attention 100.0% | 4,224 | 0.061 | 2.540 | 1.4% |
| `vectorized_elementwise_kernel` · `void at::native::vectorized_elementwise_kernel<(int)4, void at::native::<unnamed>::pow_tensor_scalar_kernel_impl<float, float>(at::TensorIteratorBase &, T2)::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>>(int, T2, T3)` | Attention 56.3%、输入 RMSNorm 20.8%、Attention 后 RMSNorm 20.4%、Final RMSNorm 2.1%、FFN 后 RMSNorm 0.2%、FFN 前 RMSNorm 0.2% | 8,520 | 0.055 | 2.291 | 1.3% |
| `nvjet_tst_192x192_64x4_1x2_h_bz_coopB_TNN` | Attention 100.0% | 288 | 0.044 | 1.814 | 1.0% |
| `score_mean_prefill` · `void ubiq::isa::<unnamed>::score_mean_prefill<(int)8, (int)0, (int)128, (bool)1>(const __nv_bfloat16 *, const __nv_bfloat16 *, const __nv_bfloat16 *, const int *, float *, int, int, int, int, int, int, int, int, float, bool, const int *, int, int, const int *, int, int *, int)` | Attention 100.0% | 264 | 0.040 | 1.687 | 0.9% |
| `unrolled_elementwise_kernel` · `void at::native::unrolled_elementwise_kernel<at::native::direct_copy_kernel_cuda(at::TensorIteratorBase &)::[lambda() (instance 3)]::operator ()() const::[lambda() (instance 7)]::operator ()() const::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>, (int)4, TrivialOffsetCalculator<(int)1, unsigned int>, TrivialOffsetCalculator<(int)1, unsigned int>, at::native::memory::LoadWithCast<(int)1>, at::native::memory::StoreWithCast<(int)1>>(int, T1, T2, T4, T5, T6, T7)` | Attention 后 RMSNorm 61.0%、输入 RMSNorm 17.7%、Attention 15.7%、模型边界与辅助操作 4.4%、FFN 后 RMSNorm 0.7%、Final RMSNorm 0.2%、FFN 前 RMSNorm 0.2% | 10,680 | 0.040 | 1.668 | 0.9% |
| `select_register_kernel` · `void ubiq::deepselect::detail::select_register_kernel<(int)8, (int)256, (int)544, (bool)0, (int)4, (bool)0, (bool)0>(const float *, const int *, int *, int *, int, long, int, int, const int *, float *, int, const int *, int, unsigned int *, int)` | Attention 100.0% | 288 | 0.036 | 1.508 | 0.8% |
| `gemm_bf16xfp32_kernel` · `void ubiq::router_gemm::kernels::gemm_bf16xfp32_kernel<cutlass::bfloat16_t, float, float, cute::TiledMMA<cute::MMA_Atom<cute::SM90::GMMA::MMA_64x64x16_F32BF16BF16_SS<(cute::SM90::GMMA::Major)0, (cute::SM90::GMMA::Major)0, (cute::SM90::GMMA::ScaleIn)1, (cute::SM90::GMMA::ScaleIn)1>>, cute::Layout<cute::tuple<cute::C<(int)1>, cute::C<(int)1>, cute::C<(int)1>>, cute::tuple<cute::C<(int)0>, cute::C<(int)0>, cute::C<(int)0>>>, cute::tuple<cute::Underscore, cute::Underscore, cute::Underscore>>, cute::TiledCopy<cute::Copy_Atom<cute::Copy_Traits<cute::SM90_TMA_LOAD, cute::C<(int)65536>, cute::AuxTmaParams<cute::tuple<cute::ScaledBasis<cute::C<(int)1>, (int)1>, cute::ScaledBasis<cute::C<(int)1>, (int)0>>, const cute::Layout<cute::tuple<cute::C<(int)64>, cute::C<(int)64>>, cute::tuple<cute::ScaledBasis<cute::C<(int)1>, (int)1>, cute::ScaledBasis<cute::C<(int)1>, (int)0>>> &, const cute::Swizzle<(int)3, (int)4, (int)3> &>>, cutlass::bfloat16_t>, cute::Layout<cute::tuple<cute::C<(int)1>, cute::tuple<cute::tuple<cute::tuple<cute::C<(int)64>, cute::C<(int)64>>, cute::C<(int)2>>>>, cute::tuple<cute::C<(int)0>, cute::tuple<cute::tuple<cute::tuple<cute::C<(int)64>, cute::C<(int)1>>, cute::C<(int)4096>>>>>, cute::tuple<cute::C<(int)64>, cute::C<(int)128>>>, cute::TiledCopy<cute::Copy_Atom<cute::Copy_Traits<cute::SM90_TMA_LOAD, cute::C<(int)65536>, cute::AuxTmaParams<cute::tuple<cute::ScaledBasis<cute::C<(int)1>, (int)1>, cute::ScaledBasis<cute::C<(int)1>, (int)0>>, const cute::Layout<cute::tuple<cute::C<(int)64>, cute::C<(int)64>>, cute::tuple<cute::ScaledBasis<cute::C<(int)1>, (int)1>, cute::ScaledBasis<cute::C<(int)1>, (int)0>>> &, const cute::Swizzle<(int)3, (int)4, (int)3> &>>, cutlass::bfloat16_t>, cute::Layout<cute::tuple<cute::C<(int)1>, cute::tuple<cute::tuple<cute::tuple<cute::C<(int)64>, cute::C<(int)64>>, cute::C<(int)2>>>>, cute::tuple<cute::C<(int)0>, cute::tuple<cute::tuple<cute::tuple<cute::C<(int)64>, cute::C<(int)1>>, cute::C<(int)4096>>>>>, cute::tuple<cute::C<(int)64>, cute::C<(int)128>>>, cute::TiledCopy<cute::Copy_Atom<cute::Copy_Traits<cute::SM90_TMA_LOAD, cute::C<(int)65536>, cute::AuxTmaParams<cute::tuple<cute::ScaledBasis<cute::C<(int)1>, (int)1>, cute::ScaledBasis<cute::C<(int)1>, (int)0>>, const cute::Layout<cute::tuple<cute::C<(int)64>, cute::C<(int)64>>, cute::tuple<cute::ScaledBasis<cute::C<(int)1>, (int)1>, cute::ScaledBasis<cute::C<(int)1>, (int)0>>> &, const cute::Swizzle<(int)3, (int)4, (int)3> &>>, cutlass::bfloat16_t>, cute::Layout<cute::tuple<cute::C<(int)1>, cute::tuple<cute::tuple<cute::tuple<cute::C<(int)64>, cute::C<(int)64>>, cute::C<(int)2>>>>, cute::tuple<cute::C<(int)0>, cute::tuple<cute::tuple<cute::tuple<cute::C<(int)64>, cute::C<(int)1>>, cute::C<(int)4096>>>>>, cute::tuple<cute::C<(int)64>, cute::C<(int)128>>>, cute::TiledCopy<cute::Copy_Atom<cute::Copy_Traits<cute::SM90_TMA_STORE, cute::C<(int)8192>, cute::AuxTmaParams<cute::tuple<cute::ScaledBasis<cute::C<(int)1>, (int)0>, cute::ScaledBasis<cute::C<(int)1>, (int)1>, cute::ScaledBasis<cute::C<(int)1>, (int)2>>, const cute::Layout<cute::tuple<cute::C<(int)32>, cute::C<(int)8>, cute::C<(int)1>>, cute::tuple<cute::ScaledBasis<cute::C<(int)1>, (int)0>, cute::ScaledBasis<cute::C<(int)1>, (int)1>, cute::ScaledBasis<cute::C<(int)1>, (int)2>>> &, const cute::Swizzle<(int)3, (int)4, (int)3> &>>, float>, cute::Layout<cute::tuple<cute::C<(int)1>, cute::tuple<cute::tuple<cute::tuple<cute::C<(int)32>, cute::C<(int)8>>, cute::tuple<cute::C<(int)2>, cute::C<(int)8>>>>>, cute::tuple<cute::C<(int)0>, cute::tuple<cute::tuple<cute::tuple<cute::C<(int)1>, cute::C<(int)64>>, cute::tuple<cute::C<(int)32>, cute::C<(int)512>>>>>>, cute::tuple<cute::C<(int)64>, cute::C<(int)64>>>, (int)64, (int)64, (int)128, (int)3, (int)1, cute::ComposedLayout<cute::Swizzle<(int)3, (int)4, (int)3>, cute::smem_ptr_flag_bits<(int)16>, cute::Layout<cute::tuple<cute::tuple<cute::C<(int)8>, cute::C<(int)8>>, cute::tuple<cute::C<(int)64>, cute::C<(int)2>>, cute::tuple<cute::C<(int)1>, cute::C<(int)3>>>, cute::tuple<cute::tuple<cute::C<(int)64>, cute::C<(int)512>>, cute::tuple<cute::C<(int)1>, cute::C<(int)4096>>, cute::tuple<cute::C<(int)0>, cute::C<(int)8192>>>>>, cute::ComposedLayout<cute::Swizzle<(int)3, (int)4, (int)3>, cute::smem_ptr_flag_bits<(int)16>, cute::Layout<cute::tuple<cute::tuple<cute::C<(int)8>, cute::C<(int)8>>, cute::tuple<cute::C<(int)64>, cute::C<(int)2>>, cute::tuple<cute::C<(int)1>, cute::C<(int)1>>, cute::tuple<cute::C<(int)1>, cute::C<(int)2>>, cute::tuple<cute::C<(int)1>, cute::C<(int)3>>>, cute::tuple<cute::tuple<cute::C<(int)64>, cute::C<(int)512>>, cute::tuple<cute::C<(int)1>, cute::C<(int)4096>>, cute::tuple<cute::C<(int)0>, cute::C<(int)0>>, cute::tuple<cute::C<(int)0>, cute::C<(int)8192>>, cute::tuple<cute::C<(int)0>, cute::C<(int)16384>>>>>, cute::ComposedLayout<cute::Swizzle<(int)3, (int)4, (int)3>, cute::smem_ptr_flag_bits<(int)32>, cute::Layout<cute::tuple<cute::tuple<cute::C<(int)32>, cute::C<(int)2>>, cute::tuple<cute::C<(int)8>, cute::C<(int)8>>, cute::tuple<cute::C<(int)1>, cute::C<(int)1>>>, cute::tuple<cute::tuple<cute::C<(int)1>, cute::C<(int)256>>, cute::tuple<cute::C<(int)32>, cute::C<(int)512>>, cute::tuple<cute::C<(int)0>, cute::C<(int)0>>>>>, (int)4, (int)1, (int)14>(T5, T6, T7, T8, int, int, int, float, cutlass::FastDivmod, cutlass::FastDivmod, const float *, const T1 *, float *, int)` | 路由门控 100.0% | 2,088 | 0.035 | 1.467 | 0.8% |
| `vectorized_elementwise_kernel` · `void at::native::vectorized_elementwise_kernel<(int)8, at::native::bfloat16_copy_kernel_cuda(at::TensorIteratorBase &)::[lambda(float) (instance 1)], std::array<char *, (unsigned long)2>>(int, T2, T3)` | Attention 99.6%、Dense FFN 0.3%、LM head 0.1% | 6,384 | 0.033 | 1.386 | 0.8% |
| `device_kernel` · `void cutlass::device_kernel<flash::enable_sm90_or_later<flash::FlashAttnFwdSm90<flash::CollectiveMainloopFwdSm90<(int)2, cute::tuple<cute::C<(int)1>, cute::C<(int)1>, cute::C<(int)1>>, cute::tuple<cute::C<(int)128>, cute::C<(int)160>, cute::C<(int)128>>, (int)128, cutlass::bfloat16_t, float, cutlass::arch::Sm90, (bool)0, (bool)0, (bool)0, (bool)1, (bool)0, (bool)0, (bool)0, (bool)1, (bool)1, (bool)1, (bool)0, (bool)0, cutlass::bfloat16_t, (int)1>, flash::CollectiveEpilogueFwd<cute::tuple<cute::C<(int)128>, cute::C<(int)128>, cute::C<(int)160>>, cute::tuple<cute::C<(int)1>, cute::C<(int)1>, cute::C<(int)1>>, cutlass::bfloat16_t, cutlass::arch::Sm90, (int)256, (bool)1, (bool)1, (bool)0, (bool)0, (int)1>, flash::VarlenDynamicPersistentTileScheduler<(int)128, (int)160, (int)256, (int)128, (bool)0, (bool)1, (bool)1, (bool)0, (bool)0, (bool)1>>>>(T1::Params)` | Attention 100.0% | 1,560 | 0.032 | 1.343 | 0.7% |
| `_pack_latent_and_shared` | BF16 MegaMoE 与 latent fusion 100.0% | 2,088 | 0.031 | 1.290 | 0.7% |
| `reshape_and_cache_flash_kernel` · `void vllm::reshape_and_cache_flash_kernel<__nv_bfloat16, __nv_bfloat16, (vllm::Fp8KVCacheDataType)0>(const T1 *, const T1 *, T2 *, T2 *, const long *, long, long, long, long, long, int, int, int, const float *, const float *, int)` | Attention 100.0% | 2,112 | 0.028 | 1.158 | 0.6% |
| `unrolled_elementwise_kernel` · `void at::native::unrolled_elementwise_kernel<at::native::CUDAFunctor_add<float>, std::array<char *, (unsigned long)3>, (int)4, TrivialOffsetCalculator<(int)2, unsigned int>, TrivialOffsetCalculator<(int)1, unsigned int>, at::native::memory::LoadWithCast<(int)2>, at::native::memory::StoreWithCast<(int)1>>(int, T1, T2, T4, T5, T6, T7)` | 模型边界与辅助操作 100.0% | 2,088 | 0.024 | 0.994 | 0.5% |
| `elementwise_kernel` · `void at::native::elementwise_kernel<(int)128, (int)4, void at::native::gpu_kernel_impl_nocast<at::native::direct_copy_kernel_cuda(at::TensorIteratorBase &)::[lambda() (instance 3)]::operator ()() const::[lambda() (instance 12)]::operator ()() const::[lambda(c10::BFloat16) (instance 1)]>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3)` | BF16 MegaMoE 与 latent fusion 46.7%、Attention 46.1%、Embedding 7.2% | 3,240 | 0.021 | 0.894 | 0.5% |
| `multimem_all_reduce_kernel` · `void <unnamed>::multimem_all_reduce_kernel<c10::BFloat16, (int)16>(T1 *, unsigned long, unsigned int **, unsigned long, unsigned long)` | Embedding 100.0% | 48 | 0.020 | 0.841 | 0.5% |
| `vectorized_elementwise_kernel` · `void at::native::vectorized_elementwise_kernel<(int)4, at::native::CUDAFunctor_add<float>, std::array<char *, (unsigned long)3>>(int, T2, T3)` | 模型边界与辅助操作 100.0% | 2,160 | 0.018 | 0.750 | 0.4% |
| `_apply_sink_key_kernel` | Attention 100.0% | 552 | 0.016 | 0.680 | 0.4% |
| `merge_attn_states_kernel` · `void vllm::merge_attn_states_kernel<__nv_bfloat16, (unsigned int)128>(T1 *, float *, const T1 *, const float *, const T1 *, const float *, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int)` | Attention 100.0% | 1,560 | 0.015 | 0.634 | 0.3% |
| `dual_rms_kernel` · `void ubiq::rmsnorm::<unnamed>::dual_rms_kernel<(int)3072, (int)256, (bool)1, (bool)1, (bool)0, float, __nv_bfloat16>(const T6 *, const T7 *, float *, __nv_bfloat16 *, float, bool, int)` | FFN 前 RMSNorm 100.0% | 2,088 | 0.014 | 0.568 | 0.3% |
| `vectorized_elementwise_kernel` · `void at::native::vectorized_elementwise_kernel<(int)4, at::native::CUDAFunctorOnSelf_add<float>, std::array<char *, (unsigned long)2>>(int, T2, T3)` | Attention 66.9%、输入 RMSNorm 16.4%、Attention 后 RMSNorm 16.1%、Final RMSNorm 0.2%、FFN 后 RMSNorm 0.2%、FFN 前 RMSNorm 0.2% | 12,744 | 0.013 | 0.540 | 0.3% |
| `vectorized_layer_norm_kernel` · `void at::native::<unnamed>::vectorized_layer_norm_kernel<c10::BFloat16, float, (bool)1>(int, T2, const T1 *, const T1 *, const T1 *, T2 *, T2 *, T1 *)` | Attention 100.0% | 288 | 0.012 | 0.500 | 0.3% |

## BF16 ReduceScatter

Attention 输出投影及首层 Dense 下投影后，沿 token 维执行 BF16 Ring LL ReduceScatter。逐组按采集轮、层、Attention 或 Dense 位置对齐。CUDA launch 使用 CPU API 时间戳。GPU 启动与结束使用 kernel 时间戳。

| 指标 | BF16 |
| --- | --- |
| 8 卡 collective 组数 | 267 |
| GPU kernel 次数 | 2,136 |
| 累计（ms/卡/步） | 14.019 |
| 各逻辑 rank 的 CUDA launch 起点跨度（µs/次） | 4413.70 |
| 最早到最晚 GPU 启动（µs/次） | 18.73 |
| 各 GPU 启动到最晚 GPU 启动（µs/次） | 10.47 |
| 最晚 GPU 启动到各 GPU 结束（µs/次） | 147.05 |
| 最早到最晚 GPU 结束（µs/次） | 8.61 |

## 计时与证据

### 采集口径

使用固定输入、seed 和 2,304 个 KV cache 块。DeepGEMM 用 CUDA 12.9 构建。13 次请求均进入 SP。每轮先取最慢 rank，再计算无采集和采集中位数。Router 门控权重以 FP32 存储，热点 GEMM 使用双 BF16 Tensor Core 并输出 FP32。

| 阶段 | 最慢 rank TTFT（ms） |
| --- | --- |
| 预热 | 21913.782、198.167、198.461 |
| 无采集 | 197.039、196.882、196.676、196.507、196.920、198.411、198.954 |
| 采集中 | 202.731、200.240、198.865 |

Trace 用进程 ID 和 CUDA correlation ID 把 kernel 关联到 launch，按 step、层和模块 NVTX 归因。采集含 24 个 step 范围和 2,112 个层范围。

### FLOP 计数口径

每卡有效 TFLOP/s = 模型 FLOP ÷（未取整的 ms × 10⁹）。FLOP 为可核算的线性投影与 attention 模型量，实测时间来自 kernel duration。通信、重排、逐元素算术和无法可靠核算的 padding 不计入本页 FLOP。

- GEMM 计 2MNK。Attention TP 每卡 6 个 Q heads 和 1 个 KV heads。Dense FFN 使用 TP 切分宽度 1,536，共享专家使用完整宽度 3,072 与 1,024 个本地 token。
- ISA 以 Σmin(t, 2176) 近似因果选中对数，SWA 按含自身的 513 token 窗口并计 sink。选块计算层计入 indexer 投影及打分点积。
- 每个 EP rank 持有 64 个专家。Routed GEMM 以每步 12,288 个有效槽位的均衡路由模型计 FLOP，实际 kernel duration 包含路由不均与对齐开销。


### 运行源码与证据

DeepGEMM 提交 `c4fff681773702083839d6573b8d0b6a4532aa5d`。

[BF16 MegaMoE 与融合投影源码](https://github.com/shifangx/DeepGEMM/blob/c4fff681773702083839d6573b8d0b6a4532aa5d/deep_gemm/mega/bf16_latent.py#L60) · [BF16 采集源码](../repro/profile_deepgemm_moe.py) · [复现步骤](../README.md)
