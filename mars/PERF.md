# PERF — 性能台账

## 口径

- 真机 Mars GPU（htcore1000），fa-venv torch 2.13 Mars build，tilelang-mars hpcc。
- DeepSelect TopK：median-50，CUDA events；对照 = torch.topk（同形状同 dtype）。
- kernel 集（tilelang_ops）：编译期验证为主（53/53），运行期性能属 Phase 2 集成范畴。

## DeepSelect TopK 实测（tilelang vs torch.topk）

| 形状 | 场景 | tilelang | torch | ratio |
|---|---|---|---|---|
| (256, 4096, k64) | large-N | 196.4us | 302.6us | **1.54x** |
| (320, 128, k6) | MoE-gate | 70.4us | 55.8us | 0.79x |
| (64, 512, k32) | mid | 365.1us | 76.5us | 0.21x |
| (1, 2048, k512) | DSA-indexer | 2008.8us | 94.5us | 0.05x |

## 结论与优化空间（基线不是上限）

- 迭代 argmax O(k·N)：大 N 胜出（torch.topk 开销/算法随 N  scaling 不利）；
  小 N / 大 k 落后（k 轮全行归约串行）。
- **优化方向（待做）**：bitonic / radix top-k 的 warp-64 适配（htcore 64-lane），
  目标 DeepSelect 级全面 2~20x；blk_m/threads per-shape 表；fragment 受
  private memory 4KB/线程硬限约束（AGENTS.md §5.4）。
- 原始数据：`benchmarks/topk_perf_20261226.txt`。

## 平台特性优化台账

| 优化项 | 平台特性 | 前 | 后 | 收益 | 回退条件 |
|---|---|---|---|---|---|
| topk blk_m 反比缩放 | private memory 4KB/线程 | launch 失败 | 全形状可跑 | 可用性 | N 极大时 further 降 blk_m |
