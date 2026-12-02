# -*- coding: utf-8 -*-
"""城市脉搏能源领域轻量知识图谱（借鉴 SAREF4ENERGY / Brick / CIM 本体结构）。

零外部依赖的确定性内存图谱：
- 覆盖数据源、特征层、分位数预测模型、演化数字孪生（6 类人群 × 9 类设备）、
  空调需求响应策略、正式评估指标与气候审计边界。
- 支持关键字/同义词匹配种子实体并执行多跳子图扩展，输出结构化三元组与 ECharts graph spec。
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from ..config import PROJECT_FACTS
from .data_contract import make_knowledge_provenance


@dataclass(frozen=True)
class KGNode:
    id: str
    label: str
    category: str
    summary: str
    aliases: tuple[str, ...] = ()


@dataclass(frozen=True)
class KGEdge:
    source: str
    relation: str
    target: str
    weight: str = ''


KG_CATEGORIES = [
    {'name': '数据源与约束', 'itemStyle': {'color': '#2d2526'}},
    {'name': '特征与预测模型', 'itemStyle': {'color': '#c00000'}},
    {'name': '演化孪生与人群', 'itemStyle': {'color': '#8a6b52'}},
    {'name': '核心用电设备', 'itemStyle': {'color': '#a67554'}},
    {'name': '策略与评估指标', 'itemStyle': {'color': '#855a5c'}},
]
_CATEGORY_INDEX = {cat['name']: idx for idx, cat in enumerate(KG_CATEGORIES)}

_NODES: tuple[KGNode, ...] = (
    KGNode(
        id='cnd_load', label='CND 巴拿马负荷', category='数据源与约束',
        summary='2015-01-03 至 2020-06-27 共 48,048 条小时级负荷（UTC-05:00），发布于 Mendeley Data。',
        aliases=('cnd', '巴拿马', '负荷数据', '数据集', '实测负荷', '历史负荷'),
    ),
    KGNode(
        id='era5_weather', label='ERA5 三城气象', category='数据源与约束',
        summary='Tocumen / Santiago / David 三城再分析气象，仅接入数字孪生与模拟端，不进入 LSTM。',
        aliases=('era5', '气象', '温度', '气候', 'tocumen', 'santiago', 'david'),
    ),
    KGNode(
        id='wdi_pop', label='WDI 人口统计', category='数据源与约束',
        summary='世界银行 WDI 人口占比参数，用于 2015–2020 演化人群结构建模。',
        aliases=('wdi', '人口', '人群演化'),
    ),
    KGNode(
        id='climate_audit', label='气候口径审计边界', category='数据源与约束',
        summary='源数据温度季节剖面存在已知异常，所有节能结果统一降级标定为“数据剖面模拟结果”。',
        aliases=('审计', '边界', '数据剖面', '局限', '失真'),
    ),
    KGNode(
        id='feat_17d', label='17 维部署特征', category='特征与预测模型',
        summary='负荷上下文 1 维 + 工程基础 15 维（日历 8 维 + 动力学 7 维）+ 演化孪生 dt24 1 维。',
        aliases=('17维', '特征', '日历', '动力学', 'dt24', '输入'),
    ),
    KGNode(
        id='q_lstm', label='分位数 LSTM 主模型', category='特征与预测模型',
        summary='2 层隐藏元 96（seed=42, 30 epochs），一次前向输出 q0.1/q0.5/q0.9，支持 1–168h 滚动外推。',
        aliases=('lstm', '分位数', '负荷预测', '预测模型', 'q0.5'),
    ),
    KGNode(
        id='conformal_gbdt', label='Split Conformal + CQR 校准', category='特征与预测模型',
        summary='在 q0.1/q0.5/q0.9 上进行残差纠偏与分布无关区间校准：2019H2 独立 CQR 覆盖 87.27%，48 天变化期单侧 91.75% / 双侧 90.97%。',
        aliases=('conformal', 'gbdt', 'cqr', '校准', '区间', '覆盖率'),
    ),
    KGNode(
        id='evo_twin', label='演化数字孪生引擎', category='演化孪生与人群',
        summary='6 类人群 × 9 类设备行为状态机，自底向上聚合基线（corr=0.685 vs 静态 0.5054），负责解释与干预。',
        aliases=('数字孪生', '孪生', '状态机', '6×9', 'dt', '主动端'),
    ),
    KGNode(
        id='cohort_ind', label='工业人口', category='演化孪生与人群',
        summary='三班倒工业生产活动主体，在系统高峰时段常居人群负荷贡献前列，关联工业设备。',
        aliases=('工业人口', '工业人群', '工业'),
    ),
    KGNode(
        id='cohort_office', label='上班族', category='演化孪生与人群',
        summary='早晚通勤与办公用电主体，与照明、电子设备、空调制冷相关性高。',
        aliases=('上班族', '办公'),
    ),
    KGNode(
        id='cohort_student', label='学生', category='演化孪生与人群',
        summary='受 school_period 校历影响明显的学习作息群体。',
        aliases=('学生', '学校'),
    ),
    KGNode(
        id='cohort_wfh', label='居家办公', category='演化孪生与人群',
        summary='日间居家电子设备与空调制冷渗透提升，疫情期（2020H1）权重演化显著。',
        aliases=('居家办公', '居家', '疫情'),
    ),
    KGNode(
        id='cohort_elder', label='老年人', category='演化孪生与人群',
        summary='全天居家平稳作息人群，基础设备与温控负荷全天分布相对均衡。',
        aliases=('老年人', '老人'),
    ),
    KGNode(
        id='cohort_biz', label='商业服务', category='演化孪生与人群',
        summary='商服营业时段照明、制冷与烹饪设备负荷突出。',
        aliases=('商业服务', '商业'),
    ),
    KGNode(
        id='dev_ac_cool', label='空调_制冷', category='核心用电设备',
        summary='典型受温度 Sigmoid 曲线驱动的可调控温控核心设备，基准制冷阈值 26°C。',
        aliases=('空调_制冷', '空调制冷', '制冷', '空调'),
    ),
    KGNode(
        id='dev_industrial', label='工业设备', category='核心用电设备',
        summary='工业人口对应高功率刚性设备，削减前需核查工艺可调能力，不可直接等同于空调削减。',
        aliases=('工业设备', '工业负荷'),
    ),
    KGNode(
        id='dev_fridge', label='冰箱', category='核心用电设备',
        summary='24 小时连续运行基荷设备，温度升高时启停占空比略升，但基本不作为温控响应对象。',
        aliases=('冰箱',),
    ),
    KGNode(
        id='dev_cooking', label='烹饪', category='核心用电设备',
        summary='具有早中晚明显用餐尖峰的短时高功率生活负荷。',
        aliases=('烹饪', '做饭'),
    ),
    KGNode(
        id='dev_other', label='其余基荷设备(5类)', category='核心用电设备',
        summary='包括热水、电子设备、洗衣烘干、照明与空调_制热，共同构成完整 9 类设备状态机。',
        aliases=('热水', '电子设备', '洗衣烘干', '照明', '空调_制热', '制热'),
    ),
    KGNode(
        id='policy_ac', label='空调阈值干预策略', category='策略与评估指标',
        summary='在基准 26°C 上执行 -3°C ~ +4°C 调节或全关；+1°C 全年平均降 32.1 MW (12.5%)，高温季 42.5 MW (15.6%)。',
        aliases=('空调策略', '需求响应', '干预', '节能', '削峰', '阈值'),
    ),
    KGNode(
        id='formal_scorecard', label='四窗口正式成绩单', category='策略与评估指标',
        summary='城市脉搏数据库 2018H2–2020H1 演化孪生点预测 MAPE 均值 1.367%（无孪生 1.470%，XGBoost 1.53%）；独立区间复核见 2019H2 CQR 与 48 天变化期回放。',
        aliases=('mape', '成绩单', '四窗口', '准确度', '指标', 'xgboost'),
    ),
    KGNode(
        id='replay_48d', label='负荷变化期 48 天回放', category='策略与评估指标',
        summary='2020-03-26–05-12（1,152h）：20 号峰值校正 MAPE 2.254%（日峰值 MAE 12.05 MW）；区间逐时备用 C 相比均匀备用 B 模拟缺口降 59.68%。',
        aliases=('封控', '变化期', '峰值校正', '备用', '缺口', '回放', '20号', '23号', '补充实验'),
    ),
)

_EDGES: tuple[KGEdge, ...] = (
    KGEdge('cnd_load', '提供实测与动力学滞后', 'feat_17d'),
    KGEdge('era5_weather', '输入温度/湿度/风速（不进LSTM）', 'evo_twin'),
    KGEdge('wdi_pop', '提供年度人群权重演化', 'evo_twin'),
    KGEdge('era5_weather', '存在季节温度剖面局限', 'climate_audit'),
    KGEdge('evo_twin', '输出 dt24 先验特征', 'feat_17d'),
    KGEdge('feat_17d', '送入被动端预测', 'q_lstm'),
    KGEdge('q_lstm', '输出三分位数并校准', 'conformal_gbdt'),
    KGEdge('q_lstm', '四窗口滚测评估', 'formal_scorecard'),
    KGEdge('q_lstm', '变化期 48 天回放验证', 'replay_48d'),
    KGEdge('conformal_gbdt', '支撑逐时区间备用分配', 'replay_48d'),
    KGEdge('evo_twin', '包含人群状态机', 'cohort_ind'),
    KGEdge('evo_twin', '包含人群状态机', 'cohort_office'),
    KGEdge('evo_twin', '包含人群状态机', 'cohort_student'),
    KGEdge('evo_twin', '包含人群状态机', 'cohort_wfh'),
    KGEdge('evo_twin', '包含人群状态机', 'cohort_elder'),
    KGEdge('evo_twin', '包含人群状态机', 'cohort_biz'),
    KGEdge('cohort_ind', '主导刚性生产设备', 'dev_industrial'),
    KGEdge('cohort_office', '日间高频开启', 'dev_ac_cool'),
    KGEdge('cohort_wfh', '居家日间依赖', 'dev_ac_cool'),
    KGEdge('cohort_biz', '营业时段强依赖', 'dev_ac_cool'),
    KGEdge('cohort_student', '校历作息驱动', 'dev_other'),
    KGEdge('cohort_elder', '全天平稳贡献', 'dev_fridge'),
    KGEdge('cohort_elder', '早晚用餐尖峰', 'dev_cooking'),
    KGEdge('evo_twin', '解释高峰时段设备构成', 'dev_ac_cool'),
    KGEdge('evo_twin', '解释高峰时段设备构成', 'dev_industrial'),
    KGEdge('dev_ac_cool', '支撑需求响应模拟', 'policy_ac'),
    KGEdge('climate_audit', '强制限定模拟口径声明', 'policy_ac'),
    KGEdge('evo_twin', '相关性提升 0.5054→0.685', 'formal_scorecard'),
)

_NODE_MAP = {n.id: n for n in _NODES}


def _match_seed_nodes(query: str) -> list[str]:
    lowered = str(query or '').lower()
    matched: list[str] = []
    for node in _NODES:
        if node.label.lower() in lowered or any(alias in lowered for alias in node.aliases):
            matched.append(node.id)
    if not matched:
        # 泛化查询返回核心枢纽节点
        return ['cnd_load', 'evo_twin', 'feat_17d', 'q_lstm', 'dev_ac_cool', 'policy_ac', 'formal_scorecard']
    return matched


def query_energy_knowledge_graph(query: str, hops: int = 2) -> dict[str, object]:
    """查询城市脉搏能源知识图谱，返回三元组、实体解释与 ECharts graph spec。"""
    hops = max(1, min(3, int(hops)))
    seeds = _match_seed_nodes(query)

    adj: dict[str, list[KGEdge]] = {n.id: [] for n in _NODES}
    for edge in _EDGES:
        adj[edge.source].append(edge)
        adj[edge.target].append(edge)

    visited: set[str] = set(seeds)
    q = deque((nid, 0) for nid in seeds)
    while q:
        cur, depth = q.popleft()
        if depth >= hops:
            continue
        for edge in adj.get(cur, ()):
            nxt = edge.target if edge.source == cur else edge.source
            if nxt not in visited:
                visited.add(nxt)
                q.append((nxt, depth + 1))

    # 控制子图可读规模在 21 节点以内
    selected_ids = list(visited)
    selected_set = set(selected_ids)
    triples = [
        {
            'source': _NODE_MAP[e.source].label,
            'relation': e.relation,
            'target': _NODE_MAP[e.target].label,
            'source_id': e.source,
            'target_id': e.target,
        }
        for e in _EDGES
        if e.source in selected_set and e.target in selected_set
    ]
    entities = [
        {
            'id': _NODE_MAP[nid].id,
            'label': _NODE_MAP[nid].label,
            'category': _NODE_MAP[nid].category,
            'summary': _NODE_MAP[nid].summary,
            'is_seed': nid in seeds,
        }
        for nid in selected_ids
    ]

    chart_spec = {
        'id': 'kg-subgraph',
        'title': '城市脉搏能源知识图谱（实体与机理关联）',
        'badge': '知识库',
        'badge_type': 'knowledge',
        'chart_type': 'graph',
        'categories': KG_CATEGORIES,
        'nodes': [
            {
                'id': ent['id'],
                'name': ent['label'],
                'category': _CATEGORY_INDEX.get(ent['category'], 0),
                'symbolSize': 34 if ent['is_seed'] else 24,
                'value': ent['summary'],
            }
            for ent in entities
        ],
        'links': [
            {
                'source': t['source_id'],
                'target': t['target_id'],
                'value': t['relation'],
            }
            for t in triples
        ],
    }

    provenance = make_knowledge_provenance('query_energy_kg').to_dict()
    seed_labels = '、'.join(_NODE_MAP[s].label for s in seeds)
    lines = [
        f'命中种子实体: {seed_labels}（{hops} 跳扩展，共 {len(entities)} 个节点 / {len(triples)} 条关系）',
        '',
        '核心实体说明:',
    ]
    for ent in entities[:8]:
        lines.append(f"- {ent['label']} [{ent['category']}]: {ent['summary']}")
    lines.append('')
    lines.append('关键语义三元组:')
    for t in triples[:12]:
        lines.append(f"- ({t['source']}) —[{t['relation']}]→ ({t['target']})")
    lines.append('')
    lines.append(
        f'核心公式指标背景: 城市脉搏数据库四窗口演化孪生 MAPE {PROJECT_FACTS["formal_metrics"]["mape"]:.3f}%、'
        f'独立区间复核单侧 {PROJECT_FACTS["formal_metrics"]["coverage"]:.2f}%（2019H2 CQR {PROJECT_FACTS["formal_metrics"]["cqr_2019h2_coverage"]:.2f}%）、'
        f'corr {PROJECT_FACTS["formal_metrics"]["corr"]:.3f}。'
    )

    return {
        'output': '\n'.join(lines),
        'summary': f'知识图谱子图检索完成：围绕【{seed_labels}】关联 {len(entities)} 个实体与 {len(triples)} 条物理/数据关系。',
        'evidence': {
            '种子实体': seed_labels,
            '子图规模': f'{len(entities)} 节点 / {len(triples)} 条边',
            '扩展跳数': f'{hops} 跳',
        },
        'boundary': provenance['caveat'],
        'provenance': provenance,
        'chart_spec': chart_spec,
        'entities': entities,
        'triples': triples,
    }
