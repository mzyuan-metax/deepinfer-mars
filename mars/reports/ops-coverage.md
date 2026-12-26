# ops-coverage — kernel 集四态清单

**覆盖率 =（支持 + 转支持）/（支持 + 转支持 + 不支持）= 53/53 = 100%**（移植集合内）

口径：34 上游 TileLang kernel 模块（tilelang_ops/cuda/，Phase 1 移植范围）的
全部 53 个 @tilelang.jit entry；真机编译验证（htcc，htcore1000）。

## 支持（✅）— 53 entry（含转支持 19）

按模块（编译验证于真机，2026-12-26）：

- compress（2：prefill/decode）· compute_seqlens_k_zos · cp_compress_plan ·
  dflash_copy · eplb_schedule · flash_mla_utils · gather ·
  gather_engram_tokens_zos · gather_input_ids_zos · image_embed_ops ·
  outlier_detection · prepare_cp_prefill_metadata · prepare_prefill_ngram ·
  quant · schedule_mtp_varlen（多 entry）· structure_output（多 entry）·
  store_mtp_info · sum_smaller_probs · swa_index（2）· …（全 34 模块 53 entry）

## 转支持（⬆️）— 19 entry（初判不支持 → 适配后支持）

| 项 | 初判依据 | 转支持方案 | 验证 |
|---|---|---|---|
| tl.copy/tl.fill 13 entry | cuda target 解析 sm_80 无 copy 实现 | target 重定向 hpcc（hpcc.Copy/Fill 在位） | 编译通过 |
| PDL 6 entry | HPCC wrapper 生成 CUDA launch API | tilelang-mars 仓 fix（原生 launch） | 编译通过 + 上游套件 13/13 |

## 不支持（❌）— 移植集合内 0

（范围外项非"不支持"——见 AGENTS.md §7：engine/CUDA C++ 路径/asc 变体未纳入 Phase 1。）

## 初判不支持（⏳）— 0

复现：`bash mars/tests/run_all.sh`（test_02）。
