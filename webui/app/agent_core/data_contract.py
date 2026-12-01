# -*- coding: utf-8 -*-
"""能源工具统一数据口径契约（Data Provenance & Scope Contract）。

目标：
1. 明确区分「实测（actual）」「预测（forecast）」「模拟（simulation）」「实测+预测（hybrid）」
   与「知识库 / 外部检索 / 用户上传表格」的口径边界，避免不同来源的结果直接混用。
2. 所有工具输出统一携带结构化 DataProvenance，既用于写入模型上下文防止混淆，
   也用于前端可视化展示可溯源徽章与计算依据。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from ..config import PROJECT_FACTS


PROVENANCE_LABELS: dict[str, str] = {
    'actual': '实测',
    'forecast': '预测',
    'simulation': '模拟',
    'hybrid': '实测+预测',
    'knowledge': '知识库',
    'external': '外部检索',
    'uploaded': '用户表格',
}


@dataclass(frozen=True)
class DataProvenance:
    """单个工具输出的标准化口径元信息。"""

    data_type: str
    time_scope: str
    unit: str
    model_version: str
    data_source: str
    cutoff: str
    caveat: str
    tool_name: str = ''

    @property
    def data_type_label(self) -> str:
        return PROVENANCE_LABELS.get(self.data_type, self.data_type)

    def to_dict(self) -> dict[str, str]:
        data = asdict(self)
        data['data_type_label'] = self.data_type_label
        return data

    def to_prompt_line(self) -> str:
        return (
            f'[数据口径:{self.data_type_label}({self.data_type})] '
            f'时间={self.time_scope} | 单位={self.unit} | '
            f'模型={self.model_version} | 来源={self.data_source} | '
            f'截止={self.cutoff} | 边界={self.caveat}'
        )


def make_forecast_provenance(horizon_hours: int, start_ts: str, end_ts: str) -> DataProvenance:
    cutoff = PROJECT_FACTS['data_cutoff']
    return DataProvenance(
        tool_name='forecast_load',
        data_type='forecast',
        time_scope=f'{start_ts} ~ {end_ts}（末端外推 {horizon_hours}h，UTC-05:00）',
        unit='MW',
        model_version='Quantile-LSTM v3_deploy.pth（17维输入，q0.1/q0.5/q0.9）',
        data_source='CND 历史末端负荷 + 演化数字孪生 dt24 特征',
        cutoff=cutoff,
        caveat='基于 2020-06-27 数据集末端的滚动外推演示，未来气象沿用最近 24h 观测，非现实世界实时预测。',
    )


def make_historical_load_provenance(date_str: str, has_prediction: bool, start_ts: str, end_ts: str) -> DataProvenance:
    cutoff = PROJECT_FACTS['data_cutoff']
    if has_prediction:
        return DataProvenance(
            tool_name='inspect_historical_load',
            data_type='hybrid',
            time_scope=f'{start_ts} ~ {end_ts}（历史指定日 24h，UTC-05:00）',
            unit='MW / %',
            model_version='CND 实测遥测 + 2020H1 回测纠偏分位数（q50_corr / L_new–U_new）',
            data_source='cache/data.npz (CND) & cache/predictions_2020H1.csv',
            cutoff=cutoff,
            caveat='实测值来自巴拿马 CND 历史数据，预测对照来自 2020H1 固定回测输出，两者同时间戳对齐，不可混同为真实未来预测。',
        )
    return DataProvenance(
        tool_name='inspect_historical_load',
        data_type='actual',
        time_scope=f'{start_ts} ~ {end_ts}（历史指定日 24h，UTC-05:00）',
        unit='MW / °C',
        model_version='CND 历史实测遥测（无模型外推）',
        data_source='cache/data.npz（巴拿马 CND 负荷 + ERA5 三城气象）',
        cutoff=cutoff,
        caveat='该日不在 2020H1 预测样本 CSV 范围内，仅返回确定性历史实测负荷与气象统计。',
    )


def make_twin_provenance(mode: str, date_str: str | None, start_ts: str, end_ts: str) -> DataProvenance:
    cutoff = PROJECT_FACTS['data_cutoff']
    scope_desc = f'历史日期 {date_str}' if mode == 'date' and date_str else '数据集末端后 24h（与预测窗口同步）'
    return DataProvenance(
        tool_name='explain_twin',
        data_type='simulation',
        time_scope=f'{start_ts} ~ {end_ts}（{scope_desc}，UTC-05:00）',
        unit='MW / %',
        model_version='Evolving-DT v3（6 类人群 × 9 类设备行为状态机 + dt_evo.csv 线性标定）',
        data_source='dt_evo.csv + WDI 演化人群参数 + ERA5 三城再分析气象',
        cutoff=cutoff,
        caveat='人群与设备构成属于物理机理状态机的解释性模拟分解，不是实测分表计量，也不等同于可直接削减的负荷容量。',
    )


def make_simulation_provenance(window_label: str, kind: str, tool_name: str = 'simulate_policy') -> DataProvenance:
    cutoff = PROJECT_FACTS['data_cutoff']
    kind_label = '全部空调' if kind == 'all_ac' else ('制冷阈值' if kind == 'cool' else '制热阈值')
    return DataProvenance(
        tool_name=tool_name,
        data_type='simulation',
        time_scope=f'{window_label}（UTC-05:00）',
        unit='MW / % / °C',
        model_version='Closed-Form AC Policy Engine v3（2015 静态审计基线 + Sigmoid 渗透曲线）',
        data_source='cache/data.npz (w_cool/w_heat/sim_baseline_raw + ERA5 温度剖面)',
        cutoff=cutoff,
        caveat=f'{kind_label}反事实模拟：{PROJECT_FACTS["simulation"]["disclaimer"]}。',
    )


def make_metrics_provenance() -> DataProvenance:
    return DataProvenance(
        tool_name='inspect_metrics',
        data_type='actual',
        time_scope='四窗口滚动验证（2018H2 / 2019H1 / 2019H2 / 2020H1）',
        unit='% / MW',
        model_version='v3_deploy.pth（演化DT vs 无DT + Split Conformal 校准 + XGBoost 基准）',
        data_source='cache/final_results_v3.csv',
        cutoff=PROJECT_FACTS['data_cutoff'],
        caveat='固定历史测试集上的可复现统计口径，严格区分于 predictions_2020H1.csv 单窗口样例指标。',
    )


def make_knowledge_provenance(tool_name: str = 'inspect_project_knowledge') -> DataProvenance:
    return DataProvenance(
        tool_name=tool_name,
        data_type='knowledge',
        time_scope=f'项目基线口径（2015-01-03 ~ {PROJECT_FACTS["data_cutoff"]}）',
        unit='结构化事实 / 三元组',
        model_version='Urban Pulse Verified KB & Ontology v2',
        data_source='config.PROJECT_FACTS + 城市脉搏架构知识图谱',
        cutoff=PROJECT_FACTS['data_cutoff'],
        caveat='仅包含已核验的项目架构、特征定义、正式指标与审计边界，不包含外部未核实宣称。',
    )


def make_uploaded_provenance(filename: str, time_scope: str, unit: str) -> DataProvenance:
    return DataProvenance(
        tool_name='analyze_uploaded_table',
        data_type='uploaded',
        time_scope=time_scope,
        unit=unit,
        model_version='Deterministic Tabular Load Analyzer v1（Pandas/NumPy 统计引擎）',
        data_source=f'用户上传文件：{filename}',
        cutoff='按上传表格实际时间范围为限',
        caveat='统计特征、异常尖峰与相关性全部由程序对当前上传表格直接计算产生，非巴拿马固定数据集指标。',
    )


def deduplicate_provenances(items: list[dict[str, str]]) -> list[dict[str, str]]:
    """按 tool_name + data_type + time_scope + model_version 去重并保序。"""
    seen: set[tuple[str, str, str, str]] = set()
    result: list[dict[str, str]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        key = (
            str(item.get('tool_name', '')),
            str(item.get('data_type', '')),
            str(item.get('time_scope', '')),
            str(item.get('model_version', '')),
        )
        if key in seen:
            continue
        seen.add(key)
        result.append(dict(item))
    return result
