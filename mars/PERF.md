# PERF — 性能台账

## 口径

- 真机 Mars GPU（htcore1000），fa-venv torch 2.13 Mars build，tilelang-mars hpcc。
- DeepSelect TopK：median-50，CUDA events；对照 = torch.topk（同形状同 dtype）。
- kernel 集（tilelang_ops）：编译期验证为主（53/53），运行期性能属 Phase 2 集成范畴。

## DeepSelect TopK 实测（tilelang vs torch.topk）— v2 hybrid（bitonic + iterative）

| 形状 | 场景 | 路径 | tilelang | torch | ratio |
|---|---|---|---|---|---|
| (320, 128, k6) | MoE-gate | bitonic | 40.2us | 48.1us | **1.20x** |
| (64, 512, k32) | mid | bitonic | 49.4us | 51.5us | **1.04x** |
| (1, 2048, k512) | DSA-indexer | bitonic | 89.1us | 94.0us | **1.05x** |
| (256, 4096, k64) | large-N | iterative | 195.6us | 247.6us | **1.27x** |

路径选择：k/N ≥ 1/32 → bitonic（O(N log²N) shared 全行降序排序）；否则 iterative
argmax（O(k·N) register fragment）。bitonic 上限 n_pad≤4096（32KB shared）。

v1（仅 iterative）对照：0.79x / 0.21x / 0.05x / 1.54x —— **最差情形 0.05x→1.05x
（20x 改善），全形状 ≥ torch.topk**。

## 结论与优化空间（基线不是上限）

- hybrid 策略达成"全形状 ≥ torch.topk"（1.04~1.27x）；bitonic 解大 k/小 N 串行劣势，
  iterative 保小 k 大 N 优势。
- **尚余优化空间（DeepSelect 级 2~20x 仍需）**：chunked bitonic top-k（DSA 样例模式，
  大 N 免全行排序）；single-pass argmax（iterative 减半归约遍数）；per-shape
  blk_m/threads 表；bitonic 编译耗时（n_pad=2048 约 6min——TILELANG_CACHE_DIR 缓存
  一次性成本，变长形状需评估）。
- 原始数据：`benchmarks/topk_perf_20261226.txt`（v1）+ v2 见 AGENTS §6。

## 平台特性优化台账

| 优化项 | 平台特性 | 前 | 后 | 收益 | 回退条件 |
|---|---|---|---|---|---|
| topk blk_m 反比缩放 | private memory 4KB/线程 | launch 失败 | 全形状可跑 | 可用性 | N 极大时 further 降 blk_m |
