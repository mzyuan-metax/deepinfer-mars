[中文版](README_CN.md)

# DeepInfer on Mars HTHPCC

## 1. Overview

DeepInfer is DeepSeek's high-performance inference framework for its
large-scale production services. This repository is a **Phase 1 kernel
extraction port** of DeepInfer to the Mars HTHPCC platform:

1. **What is ported**: DeepInfer's TileLang kernel set (34 modules /
   53 jit entries — sparse-attention / KV-cache / MoE / sampling operators
   targeting DeepSeek-V4.1) plus the DeepSelect TopK operator.
2. **Compile chain**: the [tilelang-mars](https://github.com/mzyuan-metax/tilelang-mars)
   hpcc backend (TileLang DSL → TVM TIR → htcc device code); kernels are
   JIT-compiled at run time — there is no traditional build artifact.
3. **Upstream**: <https://github.com/deepseek-ai/DeepInfer> (Apache-2.0);
   baseline `main` @ `cdd32f0` (upstream carries no version tags).
4. **Scope boundary**: the DeepInfer engine / scheduler / worker runtime is
   **not** ported — kernels are extracted and compile-verified as a
   standalone set (see Known Limitations, AGENTS.md §7).

### Versions

| Branch | Upstream | Status | Highlights |
|---|---|---|---|
| `main` | deepseek-ai/DeepInfer @ `cdd32f0` | kernel set ported | 53/53 jit entries compile on real hardware; DeepSelect TopK v2 hybrid: 8/8 correctness cases exact, ≥ torch.topk on all measured shapes (1.04–1.27x) |

## 2. Features

**Supported:**

- 34 DeepInfer TileLang kernel modules, retargeted to the hpcc backend
  (sparse-attention candidate/compress blocks, KV-cache transform/store/load,
  sampler & fused sampling, DSpark confidence head, EPLB schedule, MTP
  metadata, structured output, gather/scatter utilities, …): **53/53 jit
  entries compile on real Mars GPU hardware**.
- DeepSelect-compatible `topk()` (v2 hybrid: bitonic + iterative-argmax
  TileLang kernels): numerically exact vs `torch.topk` (values + indices)
  across 8 correctness cases; out-of-scope inputs fall back to `torch.topk`
  (semantics preserved).
- Platform shims required by the upstream kernel set: `tile_kernels`
  (device-property helpers), `PLATFORM` abstraction, `cache_common`
  import adaptations — all documented in `mars/docs/PORT-DIFF.md`.

**Not supported (this phase):**

- DeepInfer engine / scheduler / worker runtime (not ported; kernels are
  extracted and compile-verified as a standalone set).
- Upstream CUDA C++ kernel paths (kerutils sm80/sm90/sm100 intrinsics);
  warp-64 adaptation of those paths is future work.
- FP8/FP4 hardware-accelerated paths: the Mars GPU has no FP8/FP4 execution
  units; software dequantization paths apply where upstream kernels are
  format-generic.
- Upstream Ascend (NPU) kernel variants (`asc/` tree) — out of scope.

## 3. Functionality

1. **Kernel compile portability**: 53/53 jit entries compile on real hardware
   (coverage 100% of the ported set; four-state list in
   `mars/reports/ops-coverage.md`).
2. **Function API (DeepSelect TopK)**: 8/8 correctness cases exact vs
   `torch.topk`; interface-compatible core subset; list in
   `mars/reports/api-coverage.md`.
3. **Performance (DeepSelect TopK, median-50 vs `torch.topk`)**: ≥ 1.0x on
   all measured shapes — 1.20x MoE-gate (320,128,k6) / 1.04x mid (64,512,k32)
   / 1.05x DSA-indexer (1,2048,k512) / 1.27x large-N (256,4096,k64);
   per-shape data in `mars/PERF.md`.

## 4. Prompt

```text
Set up the DeepInfer Mars kernel set on a Mars HTHPCC machine:
1. Check GPU: ht-smi (pick a free card; never fight a busy one).
2. Env: export HPCC_PATH=/opt/hpcc; add $HPCC_PATH/htgpu_llvm/bin to PATH;
   LD_LIBRARY_PATH must include $HPCC_PATH/ompi/lib; HPCC_PATH before torch import.
3. Deps: tilelang-mars + torch (Mars build) + apache-tvm-ffi (see mars/requirements.txt).
4. Verify: bash mars/tests/run_all.sh  (imports + compile + TopK correctness).
5. Demo: python -c "from deep_select_mars import topk; import torch; v,i = topk(torch.rand(64,128,device='cuda'), 6); print(v.shape, i.shape)"
Full prompt and constraints: mars/PROMPT.md
```

## 5. Build

No traditional build step — the kernel set is pure Python (TileLang DSL,
JIT-compiled at run time). Environment setup:

```bash
export HPCC_PATH=/opt/hpcc
export PATH=$HPCC_PATH/htgpu_llvm/bin:$PATH
export LD_LIBRARY_PATH=$HPCC_PATH/ompi/lib:$LD_LIBRARY_PATH
pip install -r mars/requirements.txt   # offline: see mars/scripts/install_deps.sh
```

Install the package itself (pure-Python wheel):

```bash
pip install .        # from a checkout -> deepinfer_mars-<ver>-py3-none-any.whl
```

Details: `mars/QUICK_START.md`.

## 6. Verify

```bash
export HPCC_PATH=/opt/hpcc
export PATH=$HPCC_PATH/htgpu_llvm/bin:$PATH
export LD_LIBRARY_PATH=$HPCC_PATH/ompi/lib:$LD_LIBRARY_PATH
CUDA_VISIBLE_DEVICES=0 bash mars/tests/run_all.sh
```

Details and real-hardware results: AGENTS.md §6.

## 7. Run (Demo)

```python
import torch
from deep_select_mars import topk          # DeepSelect-compatible interface
values, indices = topk(torch.rand(256, 4096, device="cuda"), 64)
```

```bash
python mars/samples/topk_demo/demo.py      # runnable demo with real output
```

## 8. Requirements

- **Hardware**: Mars GPU
- **Software**: HTHPCC SDK ≥ 3.10.2.6; Linux x86_64; Python ≥ 3.10
- **Key dependencies**:

| Dependency | Version |
|---|---|
| [tilelang-mars](https://github.com/mzyuan-metax/tilelang-mars) | TileLang 0.1.13 |
| PyTorch (Mars build) | 2.13 |
| apache-tvm-ffi | 0.1.11 |

- Dependency single source of truth: `mars/requirements.txt`;
  installer: `mars/scripts/install_deps.sh` (offline-aware).

## 9. Releases

1. **No tag / Release yet** — the upstream project itself carries no version
   tags (its baseline is carried by the `main` commit), so this repository's
   baseline is likewise anchored to an upstream commit.
2. **Packaging form**: pure-Python wheel packaging is in place
   (`pyproject.toml` → `deepinfer_mars-<ver>-py3-none-any.whl`); the first
   tag / Release / wheel attachment is pending.
3. **License**: Apache-2.0 (upstream DeepInfer). See `LICENSE`.
4. **Upstream citation**: see the upstream repository README.

## Disclaimer

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.
