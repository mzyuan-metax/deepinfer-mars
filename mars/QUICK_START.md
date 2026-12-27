# QUICK_START

## 环境（真机）

```bash
export HPCC_PATH=/opt/hpcc                      # 必须先于 torch import
export PATH=$HPCC_PATH/htgpu_llvm/bin:$PATH    # htcc（kernel JIT 编译）
export LD_LIBRARY_PATH=$HPCC_PATH/ompi/lib:$LD_LIBRARY_PATH   # libmpi.so.40（tilelang import）
export PYTHONPATH=/path/to/tilelang-mars        # 或 pip 安装形态
```

依赖安装（离线感知）：

```bash
bash mars/scripts/install_deps.sh
```

安装本包（pure-Python wheel，GPU-free 构建/安装）：

```bash
pip install .        # 或: pip install deepinfer_mars-<ver>-py3-none-any.whl
```

## 验证

```bash
# GPU 纪律：ht-smi 选空闲卡；共享机配合 flock
ht-smi | tail -12
CUDA_VISIBLE_DEVICES=0 bash mars/tests/run_all.sh
```

三步：test_01 导入（34 模块）→ test_02 编译（53 jit entry，真机 htcc）→
test_03 DeepSelect TopK（正确性对拍 torch.topk + 回退路径）。

## 运行

```python
import torch
from deep_select_mars import topk
values, indices = topk(torch.rand(256, 4096, device="cuda"), 64)
```

kernel 集调用（编译验证形态）：

```python
import tilelang_ops.cuda.compress as compress   # 34 模块同理
k = compress.compress_and_update_state_prefill_tl(DIM=512, COMPRESS_RATIO=2, HAS_INDEX=False)
```

编译期参数契约（ratios=tuple、dtype=字符串、num_heads=1 等）见 AGENTS.md §5.2。
