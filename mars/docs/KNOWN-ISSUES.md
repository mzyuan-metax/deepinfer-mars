# KNOWN-ISSUES — 已知问题

| # | 现象 | 根因 | 规避 | 影响 | 状态 |
|---|---|---|---|---|---|
| KI-01 | 显式 target="cuda" kernel 编译报无 copy 实现/PDL 不支持 | Mars 解析 cuda→sm_80 | 移植统一 target="hpcc"（已落） | 14 上游文件 | 已规避 |
| KI-02 | topk 大 N launch 失败 hcErrorMemoryValueTooLarge | htcore private memory 4KB/线程 | blk_m = 8192//N 缩放（已落） | 大 N 形状 | 已规避 |
| KI-03 | topk 小 N/大 k 慢于 torch.topk（0.05~0.79x） | 迭代 argmax O(k·N) | 回退 torch.topk；优化 kernel 待做 | 性能 | 待深挖 |
| KI-04 | tile_kernels shim 为 stub（quant/torch cast 未实装） | 上游内部包不可得 | Phase 1 编译面够用；运行面按需实装 | Phase 2 | 待深挖 |
| KI-05 | TopK tie 语义 distinct-value（重复最大值收敛一项） | 迭代 argmax 掩码全部同名次 | 文档化；float logits 测度零 | 语义 | 已规避（文档） |

与 reports/ 四态清单互链；修复后状态更新（不删条目，留追溯）。
