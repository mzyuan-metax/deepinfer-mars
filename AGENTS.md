# AGENTS.md — deepinfer-mars

## 1. 仓库概述

- **是什么**：DeepInfer（deepseek-ai/DeepInfer，Apache-2.0）的 TileLang kernel
  集合 + DeepSelect TopK 算子的 Mars HTHPCC 移植（Phase 1：kernel 提取/移植）。
  上游基线 `main` @ `cdd32f0`（上游无版本 tag，以 commit 承载基线）。
- **mars 版本标识**（仓内唯一载体，§3 规范）：`deepinfer-cdd32f0-hpcc3.10.2.6`
  （上游无版本 tag → 基线 commit 占位；首次打包发布时如上游出现版本 tag 则切换）。
- **目标栈**：htcore（htcore1000/1500；编译目标经 tilelang-mars hpcc 后端，
  triple `htc-mars-hpcchca`）。
- **分支布局**：`main` = 上游 main 基线移植 + 适配优化增量提交（Conventional）。
- **运行形态**：纯 Python kernel 集合（TileLang DSL，运行期 JIT → htcc）；
  无传统构建产物。依赖 [tilelang-mars](https://github.com/mzyuan-metax/tilelang-mars)
  （本仓 kernel 的 PDL launcher 修复在 tilelang-mars 仓维护，见 §5.3）。

## 2. 迁移规则与工具

- 非全框架转换仓——**定向 kernel 移植**（上游 `tilelang_ops/cuda/*.py` + 平台
  shim）。转换/迁移规则明细见本地技能（`mars-hpcc-convert` / `mars-hpcc-github`），
  不随仓分发。
- 上游差异清单：`mars/docs/PORT-DIFF.md`（target 重定向、shim、导入适配逐项）。

## 3. 目录结构

```
tilelang_ops/          # 上游 kernel 集合（适配后）：common/cache_common/platform_mars + cuda/*.py（34 模块）
tile_kernels/          # 平台 shim（上游 DeepSeek 内部包不可得）：get_num_sms 等
deep_select_mars/      # DeepSelect TopK 移植（DeepSelect 兼容接口 + TileLang kernel + torch 回退）
mars/                  # 移植规范目录（README/QUICK_START/ENV/PERF/docs/reports/tests/scripts/samples）
```

## 4. 构建指南

无构建步骤。运行环境（**HPCC_PATH 必须先于 torch import**——mars torch 以
`USE_HPCC = bool(os.getenv("HPCC_PATH"))` 门控）：

```bash
export HPCC_PATH=/opt/hpcc
export PATH=$HPCC_PATH/htgpu_llvm/bin:$PATH
export LD_LIBRARY_PATH=$HPCC_PATH/ompi/lib:$LD_LIBRARY_PATH   # tilelang import 依赖 libmpi.so.40
export PYTHONPATH=<tilelang-mars 源码或 site-packages>
```

kernel 首次调用触发 JIT 编译（TIR → hpcc codegen → htcc）；编译缓存
`TILELANG_CACHE_DIR`。依赖安装：`mars/scripts/install_deps.sh`（离线感知）。

### 打包（pure-Python wheel）

`pyproject.toml`（setuptools，纯 Python，无 C 扩展）→ `deepinfer_mars-<ver>-py3-none-any.whl`：

```bash
python3 -m pip wheel . --no-deps -w dist/
```

- **运行时包**：`tilelang_ops`（+ `.cuda` 34 模块）、`tile_kernels`、`deep_select_mars`。
  mars/ 树（docs/tests/reports/samples）入仓库/sdist，**不入运行时 wheel**。
- **依赖**：torch / tilelang-mars / apache-tvm-ffi 由 Mars 环境提供，**不声明为
  install_requires**（mars 生态构建不在 PyPI；见 pyproject 注释 + mars/requirements.txt）。
- **版本**：初始 `0.1.0`；正式发布切 mars 版本标识（§3——wheel 本地段 PEP 440 保留 `+`）。
- **包名collision 注记**：`tile_kernels` / `tilelang_ops` 为顶层包名（对齐上游
  DeepInfer 导入结构，`tile_kernels` 是上游 DeepSeek 内部包的 shim 替身）；Mars
  生态内已知无冲突；若与同名包共存需命名空间隔离。
- **GPU-free 验证口径**：wheel 构建/安装/包结构检查不需 GPU；import 冒烟（jit 装饰
  惰性，不触 GPU 队列）亦 GPU-free；kernel 运行验证才需空闲卡。

## 5. 已知问题与规避

1. **上游 kernel `target="cuda"` 在 Mars 解析到 CUDA sm_80 target**：现象——显式
   `@tilelang.jit(target="cuda")` 的 kernel 编译报 `tl.copy requires a
   target-specific implementation ... {kind:cuda, arch:sm_80}`（tilelang-mars 未
   注册 cuda copy 实现）+ PDL kernel 报 `PDL is not supported`（sm_80 无 PDL）。
   规避/修复——**移植时统一重定向 `target="hpcc"`**（14 文件 21 处；hpcc.Copy/
   hpcc.Fill 实现位于 tilelang-mars `src/hpcc/op/`，重定向后即命中）。
2. **编译期参数契约（harness/集成必读）**：上游 jit entry 的编译期参数有严格
   契约——`kv_index_cat_tl` dtype 为**字符串**（"int32"）；`prepare_cp_mirror_tl`
   / `prepare_v4_decode_metadata_tl` 的 ratios 为 **tuple**（list 不可哈希）；
   `confidence_head_fused_tl` 断言 `has_markov_emb == (markov_rank > 0)`；
   `fused_norm_rope_cast_store_kvcache_tl` 要求 **num_heads=1**（MLA 单 KV 头）
   且 `cast_fmt == cache_layout.quantized_dtype`、V41_FORMAT 约束
   (head_dim, num_per_channels, round_sf, sf_format) == (512, 32, True, "ue8m0")；
   `gather_tl` 的 index_dtype 须整型（float 索引 → `array subscript is not an
   integer`）。真实参数取自上游 dispatch 层调用点（`tilelang_ops/<kernel>.py`）。
3. **PDL kernel 的 host launcher（tilelang-mars 仓修复）**：上游 PDL kernel
   （`T.pdl_sync`/`T.pdl_trigger`）经 tilelang-mars HPCC wrapper 曾生成 CUDA
   launch API（htcc 必败）——已在 tilelang-mars 仓修复（`fix: use native launch
   for PDL kernels on HPCC backend`，PDL 退化为 launch 时 no-op，设备侧
   grid-dependency sync 由 codegen 处理）。**此修复在 tilelang-mars 仓维护**，
   本仓依赖其 ≥ 该修复的版本。
4. **htcore private memory 4KB/线程硬限**：大 fragment（如 topk 的
   [blk_m, N] ×2）超限时 launch 报 `hcErrorMemoryValueTooLarge`（HCR：
   `private memory ... 4 KB/Thread`）。规避——fragment 按 N 反比缩放
   （deep_select_mars：`blk_m = max(1, min(64, 8192//N))`）。
5. **共享机 GPU 纪律**：目标卡有外部负载（如他人 vLLM 服务）时队列创建可挂起
   （htkwCreateQueue 模式）——`ht-smi` 选空闲卡 + flock 排队；严禁抢卡；
   结束按 PID 释放（禁 pkill -f）。

## 6. 验证状态（真机实测）

- **kernel 编译**：34 模块 / **53/53 jit entry 真机编译通过**（import 34/34；
  编译覆盖修复链：target 重定向 +17、参数契约 +5、tilelang-mars PDL launcher
  修复 +6、gather 传参 +1；从初始 24/53）。
- **DeepSelect TopK 正确性**：**8/8 用例 values+indices 与 torch.topk 完全一致**
  （MoE-gate/M128_N1024/indexer-shape(1,2048,k512)/k=N/k=1/M7_N33/bf16 回退）。
- **性能**（median-50，vs torch.topk，v2 hybrid bitonic+iterative）：MoE-gate
  (320,128,k6) **1.20x**；mid (64,512,k32) **1.04x**；DSA-indexer (1,2048,k512)
  **1.05x**；large-N (256,4096,k64) **1.27x**——全形状 ≥ torch.topk（v1 仅
  iterative 最差 0.05x→bitonic 后 1.05x）；分形状结论见 `mars/PERF.md`。
- **复现入口**：`bash mars/tests/run_all.sh`（test_01 导入 / test_02 编译 /
  test_03 DeepSelect）。
- **审计记录**：推送前 audit.sh 全树 + --text 通过（2026-12-26；X 系型号命中 1
  处已修——shim docstring，误报定性：非内容需要，删除型号泛称）。

## 7. 已知限制 / 边界

- **引擎未移植**：DeepInfer engine/scheduler/worker/entrypoints 不在本仓——
  kernel 集为独立提取（编译验证 + 可被上层框架调用），非可运行的 DeepInfer 服务。
- **TopK 性能分形状**：v2 hybrid（k/N≥1/32 → bitonic，否则 iterative）全形状
  ≥ torch.topk（1.04~1.27x）；DeepSelect 级全面 2~20x 尚需 chunked bitonic
  top-k（大 N 免全行排序）/ single-pass argmax / per-shape 调优（待做）。
- **FP8/FP4 无硬件加速**：Mars GPU 无 FP8/FP4 执行单元（平台硬件事实）；相关
  kernel 路径为软件反量化/门控语义（上游格式通用处）。
- **v1 验证子集**（deep_select_mars TileLang 路径）：2-D contiguous CUDA float32、
  1≤k≤N、无窗口/hint/output_idx——其余输入 torch.topk 回退（语义保留）。
- **tie 语义**：bitonic 路径保留全部重复副本（索引多重集与 torch.topk 一致，
  ties 内次序不保证）；iterative 路径（小 k/N）重复最大值收敛为一项
  （distinct-value）；float logits 测度零。
- 上游 `asc/`（NPU）变体与 CUDA C++（kerutils）路径未移植。

## 8. 相关技能

`mars-hpcc-github`（仓库/发布规范）· `mars-hpcc-offline-build`（离线真卡口径）·
`mars-hpcc-tilelang`（tilelang-mars 后端）· `mars-hpcc-gpu-specs`（硬件/warp64/
private memory）· `mars-hpcc-audit`（审计门禁）。技能不随仓推送，仅列名。