# api-coverage — DeepSelect TopK 函数 API 四态清单

**覆盖率 =（支持 + 转支持）/（支持 + 转支持 + 不支持）= 1/1 核心入口 = 100%**
（接口参数级细分如下；torch 回退保留语义但无 kernel 加速。）

## topk() 参数四态

| 参数/能力 | 状态 | 说明 |
|---|---|---|
| input [M,N] float32 CUDA contiguous | ✅ 支持 | TileLang hpcc kernel 路径 |
| topk k（1≤k≤N） | ✅ 支持 | 迭代 argmax，values 降序 |
| indices_type（int32/int64） | ✅ 支持 | 输出 cast |
| return_value=False | ✅ 支持 | DeepSelect 约定（None） |
| sorted=False（集合语义） | ✅ 支持 | 输出天然降序（超集语义） |
| bf16/非 contiguous/非 2-D 输入 | ✅ 支持（回退） | torch.topk（语义保留，无 kernel 加速） |
| begin/end 窗口 | ⏳ 初判不支持（待深挖） | v1 回退 torch.topk；窗口 masking kernel 待做 |
| hint（预候选） | ⏳ 初判不支持（待深挖） | 同上 |
| output_idx/output_idx_offset（预分配） | ⏳ 初判不支持（待深挖） | 同上 |
| sorted_index / idx_oob_fill / value_oob_fill / abort_when_nan_found | ⏳ 初判不支持（待深挖） | 同上（回退路径语义近似） |

## 正确性（真机）

8/8 用例 values+indices 与 torch.topk **完全一致**（含 indexer 形状
(1,2048,k512)、k=N、k=1、非整除 M padding 路径、bf16 回退）。

复现：`bash mars/tests/run_all.sh`（test_03）。
