# PROMPT — 完整提示词

```text
任务：在 Mars HTHPCC 真机上验证/运行 deepinfer-mars kernel 集。

前置（会话门禁）：加载 mars-hpcc-github / mars-hpcc-offline-build /
mars-hpcc-tilelang / mars-hpcc-gpu-specs 技能；读 AGENTS.md（约束/踩坑/参数契约）。

1. GPU 纪律：ht-smi | tail -12 选空闲卡（Process 段无进程）；有外部负载
   （如他人推理服务）严禁抢卡——排队（flock -w <秒> <lock>）或换卡；
   结束按 PID 释放，禁 pkill -f。
2. 环境：export HPCC_PATH=/opt/hpcc（先于 torch）；PATH 加
   $HPCC_PATH/htgpu_llvm/bin；LD_LIBRARY_PATH 加 $HPCC_PATH/ompi/lib；
   PYTHONPATH 指向 tilelang-mars。
3. 验证：CUDA_VISIBLE_DEVICES=<空闲卡> bash mars/tests/run_all.sh
   （test_01 导入 34 模块 / test_02 编译 53 jit entry / test_03 TopK 对拍）。
4. kernel 调用契约（AGENTS.md §5.2）：ratios=tuple；kv_index_cat dtype=字符串
   "int32"；dflash has_markov_emb==(markov_rank>0)；fused_transform num_heads=1
   + cast_fmt==cache_layout.quantized_dtype；gather index_dtype=整型。
5. 结论落盘：编译/测试结果写文件回读；性能数字进 mars/PERF.md 台账口径
   （median + 形状 + 对照）。

禁止：SDK 版本号/GPU 型号写入对外文本；抢卡；pkill -f；未验证结论入报告。
```
