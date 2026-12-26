# PORT-DIFF — 相对上游差异清单

上游：deepseek-ai/DeepInfer @ `cdd32f0`（main）。本仓为 **Phase 1 定向移植**
（TileLang kernel 集合 + DeepSelect），非全框架转换。

## 1. 上游文件适配（tilelang_ops/）

| 项 | 差异 | 原因 |
|---|---|---|
| `cuda/*.py`（14 文件 21 处） | `@tilelang.jit(target="cuda")` → `target="hpcc"` | Mars 上 cuda target 解析为 sm_80（无 copy 实现/无 PDL）；hpcc.Copy/hpcc.Fill 在 tilelang-mars src/hpcc/op/ |
| `cache_common.py` | `from deepinfer import PLATFORM` → `from .platform_mars import PLATFORM`；`from deepinfer...common import` → `from .common import` | 脱离 DeepInfer 包上下文独立成仓（PLATFORM 仅 fp8_sf_type 运行时引用） |
| `cuda/load_paged_kv_cache.py` | `from deepinfer...cache_common import` → `from ..cache_common import` | 同上（包内相对导入） |
| 其余 `cuda/*.py`（20 文件） | 零改动（上游原样，默认 target→auto→hpcc） | — |

## 2. Mars 新增文件（非上游）

| 文件 | 性质 |
|---|---|
| `tilelang_ops/platform_mars.py` | PLATFORM stub（fp8_sf_type=uint8；上游 deepinfer.PLATFORM 最小替身） |
| `tile_kernels/`（包） | 上游 DeepSeek 内部包 shim：get_num_sms（torch 设备属性/环境兜底 104）+ set_pdl/use_deterministic_algorithms/set_token_alignment no-op + quant/torch stub（Phase 2 实装） |
| `deep_select_mars/` | DeepSelect TopK 移植（上游 CUDA kerutils 路径不移植——SM 专属 intrinsics；TileLang 迭代 argmax 重写 + torch 回退） |
| `tilelang_ops/__init__.py`、`cuda/__init__.py` | 空包标记（上游 cuda/__init__.py 本就为空） |

## 3. 上游未纳入（范围外）

engine/ worker/ entrypoints/ distributed/ huggingface/ model_executor（除
layers/tilelang_ops）/ vendor 子模块（FlashMLA/DeepGEMM/DeepEP/DeepSelect 源）/
asc/（NPU 变体）/ DeepSelect 上游 CUDA C++（csrc/kerutils）。

## 4. 依赖的平台仓修复

- **tilelang-mars**：`fix: use native launch for PDL kernels on HPCC backend`
  （HPCC wrapper PDL launcher 曾生成 CUDA launch API）——**在 tilelang-mars 仓
  维护**，本仓依赖 ≥ 该修复版本。非本仓源码成果，归属显式标注。
