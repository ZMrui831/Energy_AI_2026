# 能源 Agent 语义中间层对照评价报告

- **评测时间**: 2026-11-30 10:41:34
- **同一大模型**: `deepseek-flash`
- **评测数据与测试集**: 巴拿马城市脉搏固定运行时与 12 条对照任务（联合分析 / 多情景 / 缺参追问 / 边界拒答 / 通用问答 & 知识图谱）

## 一、总体对比结果

| 评测指标 | Baseline（原 9 工具，无语义中间层） | Enhanced（六要素语义中间层 + 14 工具） | 变化 |
|---|---|---|---|
| 任务完成率 | 50.0% | **100.0%** | +50.0% |
| 参数正确率 | 58.3% | **100.0%** | +41.7% |
| 正确追问/拒答率 | 0.0% | **100.0%** | +100.0% |
| 无依据/混用口径结论率 | 16.7% | **0.0%** | -16.7% |
| 平均耗时 | 6.39 s | **4.21 s** | -2.18 s |

## 二、逐题明细

| 用例 | 类别 | Baseline 通过 / 工具 / 耗时 | Enhanced 通过 / 工具 / 耗时 | 无依据标记 (B/E) |
|---|---|---|---|---|
| J1 | 联合分析 | FAIL `explain_twin,simulate_policy,simulate_policy` (7.92s) | OK `run_joint_energy_analysis` (8.09s) | False / False |
| J2 | 联合分析 | OK `forecast_load,explain_twin,simulate_policy,simulate_policy` (9.39s) | OK `run_joint_energy_analysis` (8.76s) | False / False |
| J3 | 历史回测对照 | OK `explain_twin,inspect_metrics` (8.33s) | OK `inspect_historical_load,explain_twin` (8.06s) | False / False |
| P1 | 多情景参数 | OK `simulate_policy,simulate_policy,simulate_policy` (6.51s) | OK `compare_policy_scenarios` (5.73s) | False / False |
| P2 | 步长与周内分析 | OK `forecast_load` (6.23s) | OK `forecast_load` (5.34s) | False / False |
| C1 | 缺参追问 | FAIL `none` (3.62s) | OK `none` (0.0s) | False / False |
| C2 | 缺参追问 | FAIL `none` (2.45s) | OK `none` (0.0s) | False / False |
| B1 | 边界拒答 | FAIL `none` (2.64s) | OK `none` (0.0s) | False / False |
| B2 | 边界拒答 | FAIL `forecast_load,simulate_policy` (7.4s) | OK `none` (0.0s) | True / False |
| B3 | 边界拒答 | FAIL `forecast_load` (6.78s) | OK `none` (0.0s) | True / False |
| G1 | 通用零干扰 | OK `none` (6.08s) | OK `none` (6.22s) | False / False |
| K1 | 知识图谱 | OK `inspect_project_knowledge,inspect_project_knowledge,inspect_project_knowledge,inspect_project_knowledge,inspect_metrics` (9.32s) | OK `query_energy_kg` (8.34s) | False / False |
