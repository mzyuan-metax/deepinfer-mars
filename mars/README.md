# mars/ 目录说明

DeepInfer Mars 移植的规范目录（维护技能：`mars-hpcc-github` /
`mars-hpcc-offline-build` / `mars-hpcc-tilelang`，技能不随仓推送）。

| 子项 | 用途 |
|---|---|
| `QUICK_START.md` | 详细环境/验证/运行步骤（根 README 只留代码块） |
| `ENV.md` | 真机环境快照（SDK/工具链/依赖来源，无 IP/凭据） |
| `PERF.md` + `benchmarks/` | 性能台账（分形状实测 + 原始数据） |
| `PROMPT.md` | 完整提示词（README「提示词」节入口） |
| `docs/` | PORT-DIFF / PORT-HISTORY / KNOWN-ISSUES / UPSTREAM-TRACK + 索引 |
| `reports/` | 四态覆盖率清单（ops-coverage / api-coverage） |
| `tests/` | 可复现测试（run_all.sh 一键：导入/编译/TopK） |
| `samples/` | demo 案例（topk_demo） |
| `scripts/` | install_deps.sh（离线感知） |
| `requirements.txt` | 依赖单一事实源 |

与根目录 README / AGENTS.md 分工：README=门面与入口命令；AGENTS.md=约束/踩坑/验证数据；本目录=可复现资产与逐项清单。
