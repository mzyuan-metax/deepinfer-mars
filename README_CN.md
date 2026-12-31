[English](README.md)

# DeepInfer on Mars HTHPCC

## 1. 概述

DeepInfer 是 DeepSeek 面向其大规模生产服务的高性能推理框架。本仓库是 DeepInfer
到 Mars HTHPCC 平台的 **Phase 1 kernel 提取移植**：

1. **移植内容**：DeepInfer 的 TileLang kernel 集合（34 模块 / 53 个 jit entry——
   面向 DeepSeek-V4.1 的稀疏注意力 / KV cache / MoE / 采样算子）+
   DeepSelect TopK 算子。
2. **编译链**：[tilelang-mars](https://github.com/mzyuan-metax/tilelang-mars)
   hpcc 后端（TileLang DSL → TVM TIR → htcc 设备代码）；kernel 运行期 JIT
   编译——无传统构建产物。
3. **上游**：<https://github.com/deepseek-ai/DeepInfer>（Apache-2.0）；基线
   `main` @ `cdd32f0`（上游无版本 tag，基线由 commit 承载）。
4. **范围边界**：DeepInfer 引擎 / 调度器 / worker 运行时**未移植**——kernel
   集作为独立集合提取并编译验证（见已知限制，AGENTS.md §7）。

### 版本

| 分支 | 上游 | 状态 | 要点 |
|---|---|---|---|
| `main` | deepseek-ai/DeepInfer @ `cdd32f0` | kernel 集合已移植 | 53/53 jit entry 真机编译通过；DeepSelect TopK v2 hybrid：8/8 正确性用例精确、全实测形状 ≥ torch.topk（1.04–1.27x） |

## 2. 特性

**支持项：**

- 34 个 DeepInfer TileLang kernel 模块，重定向至 hpcc 后端（稀疏注意力候选/压缩块、
  KV cache 变换/存储/加载、采样器与融合采样、DSpark 置信头、EPLB 调度、MTP 元数据、
  结构化输出、gather/scatter 工具等）：**53/53 jit entry 在 Mars GPU 真机编译通过**。
- DeepSelect 兼容 `topk()`（v2 hybrid：bitonic + 迭代 argmax TileLang
  kernel）：8 个正确性用例与 `torch.topk` 数值完全一致（values + indices）；
  范围外输入回退 `torch.topk`（语义保留）。
- 上游 kernel 集所需平台 shim：`tile_kernels`（设备属性助手）、`PLATFORM` 抽象、
  `cache_common` 导入适配——均记录于 `mars/docs/PORT-DIFF.md`。

**不支持项（本阶段）：**

- DeepInfer 引擎 / 调度器 / worker 运行时（未移植；kernel 集作为独立集合提取并
  编译验证）。
- 上游 CUDA C++ kernel 路径（kerutils sm80/sm90/sm100 intrinsics）；其 warp-64
  适配为后续工作。
- FP8/FP4 硬件加速路径：Mars GPU 无 FP8/FP4 执行单元；上游 kernel 为格式通用处
  适用软件反量化路径。
- 上游 Ascend（NPU）kernel 变体（`asc/` 目录）——不在范围。

## 3. 功能

1. **kernel 编译移植性**：53/53 jit entry 真机编译通过（移植集合覆盖率
   100%；四态清单见 `mars/reports/ops-coverage.md`）。
2. **函数 API（DeepSelect TopK）**：8/8 正确性用例与 `torch.topk` 完全一致；
   接口兼容核心子集；清单见 `mars/reports/api-coverage.md`。
3. **性能（DeepSelect TopK，median-50 vs `torch.topk`）**：全实测形状
   ≥ 1.0x——MoE-gate (320,128,k6) 1.20x / mid (64,512,k32) 1.04x /
   DSA-indexer (1,2048,k512) 1.05x / large-N (256,4096,k64) 1.27x；
   分形状数据见 `mars/PERF.md`。

## 4. 提示词

```text
在 Mars HTHPCC 机器上搭建 DeepInfer Mars kernel 集合：
1. 查 GPU：ht-smi（选空闲卡；严禁与负载卡争抢）。
2. 环境：export HPCC_PATH=/opt/hpcc；PATH 加 $HPCC_PATH/htgpu_llvm/bin；
   LD_LIBRARY_PATH 须含 $HPCC_PATH/ompi/lib；HPCC_PATH 先于 torch 导入。
3. 依赖：tilelang-mars + torch（Mars 版）+ apache-tvm-ffi（见 mars/requirements.txt）。
4. 验证：bash mars/tests/run_all.sh（导入 + 编译 + TopK 正确性）。
5. Demo：python -c "from deep_select_mars import topk; import torch; v,i = topk(torch.rand(64,128,device='cuda'), 6); print(v.shape, i.shape)"
完整提示词与约束：mars/PROMPT.md
```

## 5. 编译

无传统构建步骤——kernel 集合为纯 Python（TileLang DSL，运行期 JIT 编译）。环境准备：

```bash
export HPCC_PATH=/opt/hpcc
export PATH=$HPCC_PATH/htgpu_llvm/bin:$PATH
export LD_LIBRARY_PATH=$HPCC_PATH/ompi/lib:$LD_LIBRARY_PATH
pip install -r mars/requirements.txt   # 离线：见 mars/scripts/install_deps.sh
```

详细步骤：`mars/QUICK_START.md`。

## 6. 验证

```bash
export HPCC_PATH=/opt/hpcc
export PATH=$HPCC_PATH/htgpu_llvm/bin:$PATH
export LD_LIBRARY_PATH=$HPCC_PATH/ompi/lib:$LD_LIBRARY_PATH
CUDA_VISIBLE_DEVICES=0 bash mars/tests/run_all.sh
```

详细条件与真机结果：AGENTS.md §6。

## 7. 运行（Demo）

```python
import torch
from deep_select_mars import topk          # DeepSelect 兼容接口
values, indices = topk(torch.rand(256, 4096, device="cuda"), 64)
```

```bash
python mars/samples/topk_demo/demo.py      # 可运行 demo（含真实输出记录）
```

## 8. Requirements

- **硬件**：Mars GPU
- **软件**：HTHPCC SDK ≥ 3.10.2.6；Linux x86_64；Python ≥ 3.10
- **关键依赖**：

| 依赖 | 版本 |
|---|---|
| [tilelang-mars](https://github.com/mzyuan-metax/tilelang-mars) | TileLang 0.1.13 |
| PyTorch（Mars 版） | 2.13 |
| apache-tvm-ffi | 0.1.11 |

- 依赖单一事实源：`mars/requirements.txt`；安装脚本：`mars/scripts/install_deps.sh`
  （离线感知）。

## 9. Release 情况

1. **暂无 tag / Release**——上游项目自身无版本 tag（基线由 `main` commit
   承载），本仓基线同样以上游 commit 为锚点。
2. **打包形态**：纯 Python wheel 打包已在位（`pyproject.toml` →
   `deepinfer_mars-<ver>-py3-none-any.whl`）；首次 tag / Release / wheel
   附件待发布。
3. **许可**：Apache-2.0（上游 DeepInfer）。见 `LICENSE`。
4. **上游引用**：见上游仓库 README。

## 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.
