# topk_demo — DeepSelect-Mars TopK 演示

## 运行

```bash
export HPCC_PATH=/opt/hpcc
export PATH=$HPCC_PATH/htgpu_llvm/bin:$PATH
export LD_LIBRARY_PATH=$HPCC_PATH/ompi/lib:$LD_LIBRARY_PATH
CUDA_VISIBLE_DEVICES=0 python mars/samples/topk_demo/demo.py
```

## 内容

1. MoE-gate 形（320,128,k6）：tilelang kernel 路径，打印 row0 top-6。
2. large-N 形（256,4096,k64）：TileLang kernel（1.54x vs torch.topk）+ torch.topk 对拍。
3. bf16 回退路径（torch.topk，语义保留）。

## 预期输出

末行 `DEMO_OK`；values-match/indices-match 均 True。真实运行记录见 `result_20261226.txt`。
