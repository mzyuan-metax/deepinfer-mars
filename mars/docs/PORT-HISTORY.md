# PORT-HISTORY — 移植记录

| 日期 | 上游基线 | SDK | 适配改动 | 性能优化项 | 真机验证结论 | 分支/tag |
|---|---|---|---|---|---|---|
| 2026-12-26 | deepseek-ai/DeepInfer @ cdd32f0 | 3.10.2.6 | Phase 1：34 TileLang kernel 模块 target 重定向（14 文件）+ cache_common/load_paged 导入适配 + tile_kernels/PLATFORM shim | topk blk_m 反比缩放（private memory 4KB 规避） | 53/53 jit entry 编译通过；DeepSelect TopK 8/8 exact；large-N 1.54x | main（初始基线） |
| 2027-01-01 | deepseek-ai/DeepInfer @ cdd32f0 | 3.10.2.6 | pyproject version 加 mars 版本标识 local segment（packaging-only、零功能代码） | — | — | v0.1.0 tag @cfbd33d；发布 wheel 由 cfbd33d+pyproject local-segment commit 构建 |

## 转支持记录

| 项 | 初判 | 转支持 | 根因 | 适配方案 | 验证 |
|---|---|---|---|---|---|
| PDL kernel 编译（6 entry） | 初判不支持（tilelang-mars hpcc 无 CUDA PDL launch API → htcc 必败） | 2026-12-26 | HPCC wrapper pdl_sync_map 分支复用 CUDA launch 模板 | tilelang-mars 仓 fix（原生 <<<>>> launch，PDL launch 时 no-op） | 6 entry 编译通过 + mars/tests 13/13 |
| tl.copy/tl.fill（13 entry） | 初判不支持（hpcc 无 copy 实现——按 cuda target 查找） | 2026-12-26 | 上游 target="cuda" 在 Mars 解析 sm_80 | target 重定向 hpcc（hpcc.Copy/Fill 本就在位） | 13 entry 编译通过 |

## 反哺去向

| 类别 | 目标技能 | 经验摘要 | 日期 |
|---|---|---|---|
| ② 平台 | mars-hpcc-tilelang | HPCC wrapper PDL launcher 修复（已入 tilelang-mars 仓 + AGENTS 已知问题 3） | 2026-12-26 |
| ② 平台 | mars-hpcc-gpu-specs | htcore private memory 4KB/线程硬限实证（fragment 缩放规则） | 2026-12-26 |
| ① 项目 | （待建 mars-hpcc-deepinfer） | 本仓全部经验（Phase 1） | 2026-12-26 |
