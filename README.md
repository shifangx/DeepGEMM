# IQuest-M2 BF16 实验

- [总体概览](reports/iquest_m2_mimo_h200_comparison.md)包含 IQuest-M2 BF16 与 MiMo-V2-Flash 公开结果的 Decode 和 Prefill 对比。
- [8K Prefill 算子耗时](reports/8k_prefill_forward_analysis_tp8_sp_ep8_deepgemm.md)包含 TP8+SP+EP8 的整网 Forward、88 层分解、4 个代表层的模块和 kernel 耗时、全网热点及 BF16 ReduceScatter。单步试验的 TTFT 中位数为 196.920 ms，采集时为 200.240 ms。

总体概览的长度和并发扫测采用各表注明的测量口径。下面的整网命令复现第二份报告的 8,192 token 单请求、单步 prefill、输出 1 token 实验。BF16 dummy 权重和合成输入适用于吞吐与延迟测量。

## 构建 BF16 DeepGEMM

使用 Linux x86-64、CUDA 12.9 开发工具链、支持该 CUDA 版本的驱动，以及含 PyTorch CUDA、Triton、setuptools 和 wheel 的 Python 环境。选择与目标运行时相同的 PyTorch/CUDA ABI。将 `CUDA_HOME` 指向 CUDA 工具链目录。构建脚本从公开 GitHub 获取 DeepGEMM 和子模块，固定到 `c4fff681773702083839d6573b8d0b6a4532aa5d`，从 DeepGEMM 的独立复现分支取出 CUDA 12.9 头文件兼容修复及单层 benchmark，然后安装 wheel。

```bash
bash repro/build_deepgemm.sh ./deepgemm-build
```

## 复现单层 BF16 MegaMoE

在 8 张支持 GPU P2P 的 Hopper SM90 GPU 上运行。每个 rank 使用 1,024 个 token、64 个本地专家和 top‑12 路由。合成输入覆盖融合前投影、routed L1/L2、共享 SiTU 和融合回投影。脚本输出每轮最慢 rank 的 CUDA event 耗时中位数。其计时范围是单层 MegaMoE，包含合成路由输入下的核函数与内部通信。

```bash
python3 -m torch.distributed.run --standalone --nproc-per-node=8 deepgemm-build/benchmark_sm90_bf16_latent.py
```

DeepGEMM 源码中的 `tests/test_sm90_bf16_mega_moe_latent.py` 提供与非融合实现比较的数值校验。

## 复现 88 层 8K Prefill

需要 8×H200 或显存与 GPU 互连条件满足该 BF16 配置的 Hopper 环境，以及能够加载 `M2ForCausalLM` 的 M2 vLLM 运行时。该运行时需要支持 M2 sequence parallel、ISA sparse attention、Ubiq 路由和 Triton experts，并提供 `vllm.model_executor.models.iquest_moe_m2_v10.M2MoE`。请在已有的兼容运行时环境中安装上述 DeepGEMM wheel。随附 `model/` 包含该实验的 dummy 模型配置和配置类，模型权重由 vLLM 在运行时初始化。

使用 Python 3.10 或以上的运行时解释器和支持 CUDA/NVTX 捕获及 SQLite 导出的 Nsight Systems。`PYTHON_BIN` 和 `NSYS_BIN` 可分别指定两个可执行文件。限制 CUDA 可见设备为实验所需的 8 张卡。报告渲染器只使用 Python 标准库。

```bash
bash repro/run_prefill.sh ./model ./capture-8k
python3 repro/write_forward_report.py ./capture-8k ./reports/reproduced.md
```

脚本校验 88 层、各 rank 的 SP、87 层 MegaMoE 调用以及每轮 8,192 token 单步调度。渲染器通过 NVTX 与 CUDA launch 关联 kernel，按 8 个逻辑 GPU × 3 轮归一化。SQLite、Nsight 原始文件与运行日志由命令保存到本地输出目录。若当前 Nsight 环境的 CUDA profiler API 捕获不可用，可对新的输出目录使用 `FULL_NSYS_TRACE=1`。全程捕获时，无采集阶段的 TTFT 仍可能受到 Nsight 的影响。

本分支包含采集和分析代码。整网运行依赖预先交付的兼容 M2 运行时。单层复现可直接使用公开的 DeepGEMM 源码。

[DeepGEMM BF16 源码](https://github.com/shifangx/DeepGEMM/tree/c4fff681773702083839d6573b8d0b6a4532aa5d) · [DeepGEMM 单层复现分支](https://github.com/shifangx/DeepGEMM/tree/shifang/h200-bf16-repro)
