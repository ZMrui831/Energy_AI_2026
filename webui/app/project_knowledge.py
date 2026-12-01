# -*- coding: utf-8 -*-
"""经过代码与 README 对齐的项目事实库。

该模块只暴露竞赛项目已经发布的固定口径，不读取任意本地文件，也不允许模型
自行补齐缺失事实。动态预测、策略计算仍由对应工具完成。
"""
from __future__ import annotations

import re

from .config import PROJECT_FACTS
from .replay import get_replay_summary


def _build_replay_facts() -> tuple[str, ...]:
    s = get_replay_summary()
    pm = s['point_metrics']
    ic = s['interval_coverage']
    rr = s['reserve_replay']
    st = rr['strategies']
    cqr = s['cqr_2019h2']
    return (
        f"负荷变化期独立历史回放窗口为 {s['start'][:16]} 至 {s['end_inclusive'][:16]}（{s['n_days']} 天 / {s['n_hours']} 小时，巴拿马本地钟点）。",
        (f"点预测与峰值校正（A 无孪生 → 19号服务孪生 → B 20号孪生+峰值校正）："
         f"MAPE 由 {pm['no_twin_mw']['mape_pct']:.3f}% 降至 {pm['service_twin_mw']['mape_pct']:.3f}% 再降至 {pm['peak20_mw']['mape_pct']:.3f}%；"
         f"日峰值大小 MAE 由 {pm['no_twin_mw']['peak_size_mae_mw']:.2f} MW 降至 {pm['peak20_mw']['peak_size_mae_mw']:.2f} MW；"
         f"实测峰时 MAE 由 {pm['no_twin_mw']['true_peak_hour_mae_mw']:.2f} MW 降至 {pm['peak20_mw']['true_peak_hour_mae_mw']:.2f} MW；"
         f"峰值时刻偏差由 {pm['no_twin_mw']['peak_time_error_h']:.2f}h 降至 {pm['peak20_mw']['peak_time_error_h']:.2f}h。"),
        (f"区间覆盖独立复核：2019H2 归一化 CQR 覆盖 {cqr['coverage_pct']:.2f}%（平均宽度 {cqr['mean_width_mw']:.2f} MW，原生 {cqr['raw_coverage_pct']:.2f}%）；"
         f"2020 48 天变化期原生 q90 单侧 {ic['lstm_raw_one_sided']['pct']:.2f}%、平移 q90 {ic['shifted_lstm_one_sided']['pct']:.2f}%、"
         f"滚动校准单侧 {ic['calibrated_one_sided']['pct']:.2f}%（{ic['calibrated_one_sided']['covered_hours']}/{s['n_hours']}）、"
         f"双侧 {ic['calibrated_central']['pct']:.2f}%（{ic['calibrated_central']['covered_hours']}/{s['n_hours']}）。"),
        (f"同预算逐时备用回放（48 天总预算 {rr['shared_budget_mw_h']:.2f} MW·h，单小时上限 {rr['cap_mw']} MW）："
         f"A 均匀备用供给覆盖 {st['A']['supply_coverage_pct']:.2f}%（缺口 {st['A']['gap_hours']}h / {st['A']['gap_mwh']:.2f} MWh）；"
         f"B（20号点预测+均匀备用）覆盖 {st['B']['supply_coverage_pct']:.2f}%（缺口 {st['B']['gap_hours']}h / {st['B']['gap_mwh']:.2f} MWh）；"
         f"C（同一 20号点预测+区间逐时备用）覆盖 {st['C']['supply_coverage_pct']:.2f}%（缺口 {st['C']['gap_hours']}h / {st['C']['gap_mwh']:.2f} MWh），"
         f"相对 B 模拟缺口电量下降 {rr['b_to_c_gap_reduction_pct']:.2f}%、多覆盖 {rr['b_to_c_extra_covered_hours']} 小时。"),
        '边界说明：48 天变化期回放与 V5 四窗口成绩（平均 MAPE 1.367%）属于独立窗口口径，不可混拼；缺口为事后等预算历史模拟值，不等同于现实电网调度约束下的真实停电损失。',
    )

FACT_GROUPS = {
    'concept': {
        'label': '核心概念解释',
        'keywords': ('数字孪生', '孪生', '分位数', 'lstm', '双端', '架构', '原理', '区别', '对比', '什么意思', '概念'),
        'facts': (
            '数字孪生是物理系统的虚拟镜像：本项目把城市用电从“人”出发建模——6 类人群（上班族、学生、老年人、居家办公、商业服务、工业人口）按作息状态机开启 9 类设备，自底向上聚合出负荷基线，从而回答“这个峰值是谁、用什么设备、在什么时间造成的”。',
            '普通负荷预测主要回答“未来是多少”，数字孪生进一步回答“是谁、用什么设备、在什么时间造成”。',
            '6 类人群×9 类设备是解释性分解结构，不等于模型输入特征。',
            '分位数 LSTM 是被动端模型：15 维工程基础特征（日历 8 维 + 负荷动力学 7 维）加入 dt24 后为 16 维特征向量，再拼接负荷上下文 1 维，部署输入共 17 维；一次输出 q0.1/q0.5/q0.9。',
            '两者构成双端互补架构：被动端负责概率预测，主动端负责人群×设备溯源和空调阈值干预。',
        ),
    },
    'model': {
        'label': '预测模型与输入输出',
        'keywords': ('模型', 'lstm', '输入', '特征', '几维', '分位数', 'q0.1', 'q0.5', 'q0.9'),
        'facts': (
            '主模型为两层分位数 LSTM，hidden 96、batch 64、30 epochs，随机种子 42。',
            '工程基础特征共 15 维：日历特征 8 维 + 负荷动力学特征 7 维；加入演化孪生 dt24 后为 16 维特征向量，再拼接负荷上下文 1 维，部署模型输入共 17 维。',
            '三城 ERA5 气象不进入 LSTM，仅用于数字孪生与策略模拟。',
            '模型输出 q0.1、q0.5、q0.9；前端样例曲线使用 y、q50_corr 和 L_new/U_new。',
        ),
    },
    'twin': {
        'label': '数字孪生分类',
        'keywords': ('数字孪生', '孪生', '人群', '设备', '几类'),
        'facts': (
            '数字孪生包含 6 类人群：上班族、学生、老年人、居家办公、商业服务、工业人口。',
            '设备分为 9 类：照明、空调_制冷、空调_制热、冰箱、烹饪、热水、电子设备、洗衣烘干、工业设备。',
            '“6 类人群×9 类设备”是解释性分解结构，不等同于预测模型每时间步的 17 维输入。',
        ),
    },
    'metrics': {
        'label': '历史测试指标',
        'keywords': ('mape', '覆盖率', 'mae', 'rmse', 'r²', 'r2', '指标', '精度', '误差', 'cqr'),
        'facts': (
            'V5 四窗口点预测成绩单（2018H2–2020H1）：无孪生 MAPE 均值 1.470%，演化孪生 MAPE 均值 1.367%（点预测口径）。',
            '独立复核区间覆盖率：2019H2 独立归一化 CQR 覆盖 87.27%（平均宽度 53.47 MW）；2020 负荷变化期 48 天滚动校准单侧覆盖 91.75%、双侧覆盖 90.97%（原 V5 表格旧覆盖列已弃用）。',
            'Split Conformal 校准后的归一化半宽为 0.27–0.36。',
            'XGBoost 基准 MAPE 为 1.53%，与本工作点预测表现相当；本工作额外提供校准区间和孪生解释。',
            '孪生相关性：静态孪生 0.5054，演化孪生 0.685。',
            f"项目数据截止日期为 {PROJECT_FACTS['data_cutoff']}。",
            '这些数值只描述历史测试表现，不能证明当前现实场景中的单次预测必然准确。',
        ),
    },
    'replay': {
        'label': '负荷变化期补充实验与逐时备用回放',
        'keywords': ('封控', '变化期', '峰值校正', '备用', '缺口', '回放', '19号', '20号', '22号', '23号', 'cqr', '2019h2', '单侧', '双侧', '预算', '补充实验'),
        'facts': _build_replay_facts(),
    },
    'simulation': {
        'label': '策略模拟',
        'keywords': ('节能', '空调', '+1', '32.1', '12.5', '虚拟电厂', '调度', '现货'),
        'facts': (
            (f"项目既有 +1°C 制冷阈值剖面模拟：全年平均负荷变化 "
             f"{PROJECT_FACTS['simulation']['annual']['mw']:.1f} MW"
             f"（{PROJECT_FACTS['simulation']['annual']['pct']:.1f}%），高温季 "
             f"{PROJECT_FACTS['simulation']['high']['mw']:.1f} MW"
             f"（{PROJECT_FACTS['simulation']['high']['pct']:.1f}%），12–2 月 "
             f"{PROJECT_FACTS['simulation']['winter']['mw']:.1f} MW"
             f"（{PROJECT_FACTS['simulation']['winter']['pct']:.1f}%）。"),
            f"所有节能结果必须标注“{PROJECT_FACTS['simulation']['disclaimer']}”。",
        ),
    },
    'climate': {
        'label': '温度数据审计',
        'keywords': ('数据剖面', '气候', '温度', '年均温', '巴拿马', 'panama', 'era5'),
        'facts': (
            '审计发现源数据温度列的季节剖面与当地真实气候常识不完全一致。',
            '气象使用 ECMWF ERA5 再分析，覆盖 Tocumen、Santiago 和 David 三城。',
            '气象不进入 LSTM，因此该审计问题不影响点预测精度；气象只用于数字孪生和干预模拟，节能数字不能上升为真实城市结论。',
        ),
    },
    'ablation': {
        'label': '消融实验',
        'keywords': ('消融', '物理先验', '混合建模', '两年', '2年', '五年', '5年', '11.4'),
        'facts': (
            '2018H2：无孪生 1.080%，演化孪生 1.084%。',
            '2019H1：无孪生 1.533%，演化孪生 1.314%。',
            '2019H2：无孪生 1.293%，演化孪生 1.225%。',
            '2020H1：无孪生 1.972%，演化孪生 1.846%；四窗口均值分别为 1.470% 和 1.367%。',
        ),
    },
    'publication': {
        'label': '项目状态与发表记录',
        'keywords': ('发表', '论文', 'ieee', 'transactions', '期刊', '项目状态'),
        'facts': (
            '当前项目材料把系统定位为本科生竞赛原型。',
            '当前项目材料中没有已发表于 IEEE Transactions on Power Systems 或其他期刊的记录，因此不得宣称已经发表。',
        ),
    },
}


def inspect_project_knowledge(topic: str) -> dict:
    """按用户主题返回完整事实组；无明确命中时返回项目核心事实。"""
    normalized = re.sub(r'\s+', ' ', str(topic or '')).strip().lower()
    scored = []
    for key, group in FACT_GROUPS.items():
        score = sum(1 for keyword in group['keywords'] if keyword.lower() in normalized)
        if score:
            scored.append((score, key, group))
    scored.sort(key=lambda item: (-item[0], item[1]))
    selected = scored[:3]
    if not selected:
        selected = [(1, key, FACT_GROUPS[key]) for key in ('model', 'twin', 'metrics')]
    facts = []
    groups = []
    for _score, key, group in selected:
        groups.append({'key': key, 'label': group['label']})
        facts.extend(group['facts'])
    return {
        'topic': normalized[:200],
        'groups': groups,
        'facts': facts,
        'summary': '\n'.join(f'- {fact}' for fact in facts),
        'boundary': ('事实来自重构材料包、预测 CSV 与后端接口的统一口径；动态预测须调用预测工具，'
                     '外部现实世界事实仍须联网核验。'),
    }
