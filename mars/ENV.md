# ENV — 真机环境快照

验证环境（2026-12-26 实测口径；无 IP/凭据）：

| 项 | 值 |
|---|---|
| GPU | Mars GPU ×2（htcore1000） |
| HTHPCC SDK | /opt/hpcc（htcc 位于 htgpu_llvm/bin） |
| Python | 3.12（fa-venv 形态） |
| torch | 2.13 Mars build（USE_HPCC 经 HPCC_PATH 门控） |
| tilelang | tilelang-mars 0.1.13（源码 PYTHONPATH 或 wheel） |
| apache-tvm-ffi | 0.1.11 Mars build（与 tilelang ABI 配对） |
| 其他运行依赖 | cloudpickle / ml-dtypes / numpy / psutil / tqdm / typing-extensions / z3-solver(>=4.13,<4.15.5) / torch-c-dlpack-ext |

依赖来源（离线）：wheelhouse 本地安装（--no-index --find-links）；
tilelang 运行依赖 wheel 与 mars-hpcc-docker 生态同源。

环境变量全集见 QUICK_START；HPCC_PATH 时序为硬约束（先于 torch import）。
