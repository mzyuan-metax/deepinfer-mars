# UPSTREAM-TRACK — 上游同步追踪

| 日期 | 上游 commit/tag | 同步/取舍 | 对拍结论 | 分支 |
|---|---|---|---|---|
| 2026-12-26 | main @ cdd32f0（浅克隆基线） | Phase 1：tilelang_ops/cuda kernel 集 + 依赖 shim；engine/worker/vendor 子模块未纳入（范围外） | 53/53 编译 + TopK 8/8 | main |

上游无版本 tag（新项目，main 承载）——出现 tag 后按 §1A 评估版本分支。
追踪口径：上游 main 增量（kernel 新增/签名变化）→ 评估同步；不自动移植。
