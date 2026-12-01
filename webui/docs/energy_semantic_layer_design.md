# 能源 Agent 语义中间层与多工具联合分析设计说明

> **核心亮点**：通过语义理解与规则校验，联合调用负荷预测、数字孪生和情景模拟工具，让用户用自然语言完成可追溯的能源分析；同时保持通用问答、全网检索（Tavily）与精准安全红线完全不受干扰。

---

## 一、现有两套助手的能力剖析

| 维度 | 本地小模型助手（`/api/chat`） | 迁移增强后能源 Agent（`/api/agent` & `/api/agent/stream`） |
|---|---|---|
| **定位** | 单轮确定性问答（完全离线可用） | 通用对话内核（SJTUClaw）+ 能源语义中间层 + 14 项受控工具 |
| **路由机制** | 11 类关键词规则路由，确定性模板直出 + 可选 Qwen2.5-0.5B 润色 | `domain_hit=False` 通用问答零干预透传；能源问题生成六要素 `SemanticFrame` + LLM 多轮规划 |
| **多工具联合** | 不支持（单轮只命中 1 类固定接口） | 一句话打通「查高峰 → 查同刻孪生构成 → 多空调情景比较」与口径隔离图表 |
| **历史指定日期** | 仅支持末端外推和单独数字孪生切片，无法在同一回答中对比 2020H1 实测 vs 回测预测 | 新增 `inspect_historical_load`，覆盖 `2015-01-03 ~ 2020-06-27` 实测高峰及 `2020H1` 实测+预测+校准区间对照 |
| **多情景对比** | 不支持（一次仅算一个固定参数） | 新增 `compare_policy_scenarios`，支持 `+1°C / +2°C / +3°C / 全关 / 跨季节` 对比与边际计算 |
| **结果呈现与泛化** | 纯文本对话 | 口径区分徽章（实测/预测/模拟）、六要素语义详情、内嵌 ECharts 图表/知识图谱、Markdown 报告导出、上传 CSV 表格泛化分析 |

---

## 二、能源 Agent 与语义中间层行业/论文先进经验借鉴

1. **推理与计算分离（Neuro-Symbolic Separation of Concerns，如 CONDUCTOR / Grid-Agent）**：
   - LLM 不直接承担时序预测、状态机聚合与物理模拟计算，而是扮演“语义解析 + 多工具编排 + 可读解释组织者”。
   - 所有 MW、百分比、MAPE、异常尖峰等数字全部由确定性 Python 数值程序生成。
2. **语义数据契约与口径隔离（借鉴 SAREF4ENERGY / Brick / IEC 61970 CIM）**：
   - 统一封装 `DataProvenance` 元信息（`data_type` 显式区分 `actual` 实测、`forecast` 预测、`simulation` 模拟、`hybrid` 实测+预测、`knowledge` 知识库、`uploaded` 用户表格），杜绝不同时间尺度、不同基准（静态审计基线 vs 演化特征）直接混用。
3. **结构化语义帧与规则校验（轻量化 SHACL 约束校验思想）**：
   - 先把自然语言转换为标准六要素结构化描述：**对象（Entity）、时间（Time）、任务（Task）、参数（Params）、单位（Unit）、约束（Constraints）**。
   - 遇到缺失关键参数（例如要求“优化空调节能方案”却未给阈值幅度）或超出物理/数据范围（`1–168h` 外推、`-3°C~+4°C` 调节、`2015-01-03~2020-06-27` 范围外日期、电网实时控制）时，直接通过 `semantic-gate` 向用户追问或说明边界。
4. **可执行导向评测体系（借鉴 PowerAgent / PowerAgentBench）**：
   - 不使用 BLEU/ROUGE 等表面文本相似度指标，改用面向工程可靠性与真实性的 5 项指标：**任务完成率、参数正确率、正确追问/拒答率、无依据结论率、平均耗时**。

---

## 三、架构落地模块索引

1. **统一数据口径契约**：[`data_contract.py`](../app/agent_core/data_contract.py)
2. **六要素结构化语义中间层**：[`semantic_layer.py`](../app/agent_core/semantic_layer.py)
3. **能源知识图谱（SAREF/CIM 风格本体）**：[`knowledge_graph.py`](../app/agent_core/knowledge_graph.py)
4. **新数据表格泛化处理引擎**：[`tabular_analyzer.py`](../app/agent_core/tabular_analyzer.py)
5. **14 项受控工具集与联合分析管道**：[`tools_registry.py`](../app/agent_core/tools_registry.py)
6. **Agent 运行时、流式输出与报告生成**：[`runtime.py`](../app/agent_core/runtime.py)
7. **同模型同数据对照评测脚本**：[`eval_energy_agent.py`](../scripts/eval_energy_agent.py)
