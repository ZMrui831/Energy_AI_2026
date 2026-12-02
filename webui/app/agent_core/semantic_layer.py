# -*- coding: utf-8 -*-
"""城市脉搏轻量结构化语义中间层（Domain Semantic Middleware v2）。

核心职责：
1. 通用问题零干预：非城市脉搏 / 非上传表格 / 非能源本体关系问题返回 domain_hit=False，
   确保通用问答、Tavily 全网检索与政策查询完全不受影响。
2. 六要素语义帧（SemanticFrame）：把能源自然语言请求结构化为
   {对象(entity), 时间(time), 任务(task), 参数(params), 单位(unit), 约束(constraints)}。
3. 规则校验与追问/边界说明：
   - 缺少关键参数（如请求模拟/对比空调策略但未给阈值幅度）时明确追问；
   - 超出能力边界或数据范围（1–168h、-3~+4°C、2015-01-03~2020-06-27 之外的项目日期、
     实时天气查询、直接物理电网控制）时明确说明不支持原因并给出可行替代，绝不瞎编。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
import json
import re

from ..config import PROJECT_FACTS
from ..intent_utils import (
    BASE_AC_TEMPERATURE,
    MAX_DELTA,
    MAX_FORECAST_HOURS,
    MIN_DELTA,
    parse_forecast_horizon,
    parse_number,
    parse_temperature_action,
)
from ..state import Runtime


DATA_START_DATE = '2015-01-03'
DATA_END_DATE = PROJECT_FACTS['data_cutoff']  # 2020-06-27
_NUMBER_TOKEN = r'(?:\d+(?:\.\d+)?|[零〇一二两三四五六七八九十点半]+)'

_PROJECT_SIGNALS = (
    '城市脉搏', '本项目', '我们项目', '本系统', '这个系统', '申报书', 'readme',
    '分位数', 'lstm', 'gbdt', 'conformal', 'xgboost', '双端', '消融', '物理先验',
    '数字孪生', '孪生', 'dt24', '巴拿马', 'panama', 'era5', 'tocumen', 'santiago', 'david',
    '负荷预测', '用电负荷', '电力负荷', '负荷曲线', '峰值负荷', '峰值时刻', '峰值来源',
    '预测峰值', '负荷峰值', '负荷高峰', '用电高峰', '负荷构成', '用电构成',
    '未来24小时', '未来48小时', '未来72小时', ' mape', 'mape', 'mae', 'rmse',
    '覆盖率', '区间半宽', '相关性', '知识图谱', '本体', '实体关系',
    '变化期', '峰值校正', '逐时备用', '区间备用', '历史回放',
)
_REPLAY_SIGNALS = (
    '变化期', '封控期', '封控', '峰值校正', '逐时备用', '区间备用',
    '历史回放', '回放效果', '48 天', '48天', '2019h2', 'cqr', '补充实验',
)
_FUTURE_FORECAST_SIGNALS = ('未来', '明天', '后天', '下周', '外推')
_ENERGY_POLICY_SIGNALS = (
    '全社会用电量', '电力现货', '需求响应', '空调', '制冷阈值', '制热阈值',
    '电力系统', '负荷管理', '节能', '削峰',
)
_EXTERNAL_POLICY_MARKERS = (
    '国家能源局', '发改委', '国网', '南网', '中国', '我国', '全社会用电量',
    '政策', '规划', '实施方案', '行业报告', '电价改革', '新闻', '动态',
)
_SIMULATE_TRIGGERS = ('空调', '制冷', '制热', '供暖', '采暖', '阈值', '节能', '削峰', '需求响应')
_CONCEPT_EXPLANATION_TRIGGERS = (
    '什么是', '什么叫', '啥叫', '区别', '为什么', '为啥', '工作原理', '架构', '特征',
    '几维', '多少维', '数据来源', '气候', '审计', '消融', '可信', '准确', '精度', '覆盖率',
    '解释', '依赖关系', '关系', '关联', '原理', '机制',
)
_UNSUPPORTED_CONTROL_PATTERNS = (
    r'(?:直接|远程|自动)?(?:控制|下发|调度|切换|拉闸|断开|操作)(?:真实|实际|现场)?(?:电网|开关|变压器|机组|变电站|scada)',
    r'(?:控制|调整|调高|调低)(?:现实|实际|真实)空调',
)
_COHORT_NAMES = ('工业人口', '上班族', '学生', '居家办公', '老年人', '商业服务')
_DEVICE_NAMES = ('空调_制冷', '空调_制热', '工业设备', '冰箱', '烹饪', '热水', '电子设备', '洗衣烘干', '照明')


@dataclass
class SemanticFrame:
    """能源领域六要素结构化语义表示。"""

    entity: str
    time: dict[str, object]
    task: list[str]
    params: dict[str, object]
    unit: dict[str, str]
    constraints: dict[str, object]
    needs_clarification: bool = False
    clarification_question: str = ''
    unsupported_reasons: list[str] = field(default_factory=list)
    missing_params: list[str] = field(default_factory=list)
    recommended_pipeline: list[dict[str, object]] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _normalize_text(text: str) -> str:
    return str(text or '').lower().replace('℃', '°c').replace('摄氏度', '度')


def parse_temperature_scenarios(text: str, base: float = BASE_AC_TEMPERATURE) -> dict[str, object]:
    """从自然语言中解析单情景或多情景空调阈值调整。

    支持示例：
    - "比较空调调高 1°C 和 2°C" -> deltas=[1.0, 2.0]
    - "对比制冷阈值调高 1°C、2°C、3°C 以及关闭全部空调" -> deltas=[1.0, 2.0, 3.0], include_shutdown=True
    - "对比空调设为 27°C 和 28°C" -> deltas=[1.0, 2.0]
    - "比较调低 1°C 和调高 2°C" -> deltas=[-1.0, 2.0]
    """
    value = _normalize_text(text)
    include_shutdown = bool(
        any(t in value for t in ('全关', '关闭空调', '关闭全部空调', '关闭所有空调', '空调关闭', '全部关闭'))
        or re.search(r'(?:关闭|停用).{0,5}(?:全部|所有)?.{0,3}(?:空调|冷气)', value)
    )

    found_deltas: list[float] = []
    out_of_range: list[str] = []

    def _record_delta(delta_val: float, raw_label: str = '') -> None:
        rounded = round(float(delta_val), 4)
        if not MIN_DELTA <= rounded <= MAX_DELTA:
            msg = raw_label or f'阈值变化 {rounded:+g}°C 超出支持范围 {MIN_DELTA:+g}°C 至 {MAX_DELTA:+g}°C'
            if msg not in out_of_range:
                out_of_range.append(msg)
            return
        if all(abs(rounded - existing) > 1e-6 for existing in found_deltas):
            found_deltas.append(rounded)

    # 1. 带明确正负号的偏差（例如 +1°C、+2°C、-1.5度）
    for m in re.finditer(rf'([+-])\s*({_NUMBER_TOKEN})\s*(?:度|°?c)', value):
        num = parse_number(m.group(2))
        if num is not None:
            d = num if m.group(1) == '+' else -num
            _record_delta(d, f'阈值变化 {d:+g}°C 超出可计算范围 {MIN_DELTA:+g}°C–{MAX_DELTA:+g}°C')

    # 2. 绝对温度表达式（支持 "设为 27 度和 28 度" / "调到 27°C、28°C"）
    abs_block_re = re.compile(
        rf'(?:设(?:置)?|调|开|改)(?:到|至|为)\s*((?:{_NUMBER_TOKEN}\s*(?:度|°?c)\s*(?:和|与|及|、|,|，|以及|或)?\s*)+)'
    )
    for block in abs_block_re.finditer(value):
        seg = block.group(1)
        for item in re.finditer(rf'({_NUMBER_TOKEN})\s*(?:度|°?c)', seg):
            target = parse_number(item.group(1))
            if target is not None:
                d = round(target - base, 6)
                _record_delta(
                    d,
                    (
                        f'目标温度 {target:g}°C 超出系统支持范围 '
                        f'{base + MIN_DELTA:g}°C–{base + MAX_DELTA:g}°C，本次不执行模拟。'
                        f'请确认制冷还是制热、目标温度还是相对变化量，以及模拟窗口；'
                        f'基准温度为 {base:g}°C，可调整 {MIN_DELTA:+g}°C–{MAX_DELTA:+g}°C。'
                    ),
                )

    # 3. 方向动词引导的多个相对调整值（例如 "调高 1°C 和 2°C" / "上调 1度、2度、3度"）
    directions = (
        (1, ('调高', '上调', '提高', '升高', '增加', '开高', '调大')),
        (-1, ('调低', '下调', '降低', '减少', '开低', '调小')),
    )
    for sign, words in directions:
        joined = '|'.join(map(re.escape, words))
        rel_block_re = re.compile(
            rf'(?:{joined})(?:到|至)?\s*((?:(?:[+-]\s*)?{_NUMBER_TOKEN}\s*(?:度|°?c)\s*(?:和|与|及|、|,|，|以及|或)?\s*)+)'
        )
        for block in rel_block_re.finditer(value):
            seg = block.group(1)
            for item in re.finditer(rf'([+-]?)\s*({_NUMBER_TOKEN})\s*(?:度|°?c)', seg):
                if item.group(1) in ('+', '-'):
                    # 已在步骤 1 处理过显式正负号
                    continue
                num = parse_number(item.group(2))
                if num is not None:
                    d = sign * num
                    _record_delta(d, f'阈值变化 {d:+g}°C 超出可计算范围 {MIN_DELTA:+g}°C–{MAX_DELTA:+g}°C')

    # 4. 兜底单情景（兼容 "2度调高" 等倒装句）
    single = parse_temperature_action(text, base=base)
    if single.get('mode') == 'delta' and single.get('delta') is not None and not found_deltas:
        if single.get('error'):
            if single['error'] not in out_of_range:
                out_of_range.append(str(single['error']))
        else:
            _record_delta(float(single['delta']))

    return {
        'deltas': found_deltas,
        'include_shutdown': include_shutdown,
        'is_multi_scenario': len(found_deltas) >= 2 or (len(found_deltas) >= 1 and include_shutdown),
        'out_of_range': out_of_range,
        'single_action': single,
    }


def _extract_date(text: str) -> str | None:
    found = re.search(r'(20\d{2})\s*[-/.年]\s*(\d{1,2})\s*[-/.月]\s*(\d{1,2})\s*日?', text)
    if not found:
        return None
    value = f'{int(found.group(1)):04d}-{int(found.group(2)):02d}-{int(found.group(3)):02d}'
    try:
        datetime.strptime(value, '%Y-%m-%d')
    except ValueError:
        return None
    return value


def _extract_sim_windows(lowered: str, has_historical_date: bool = False) -> tuple[str, list[str]]:
    windows: list[str] = []
    checks = (
        ('high', ('高温季', '夏季', '夏天', '6-8月', '6—8月')),
        ('winter', ('冬季', '冬天', '12-2月', '12–2月')),
        ('annual', ('全年', '整年', '年度')),
        ('forecast', ('未来', '24小时', '24h', '明天', '外推')),
    )
    for key, terms in checks:
        if any(t in lowered for t in terms) and key not in windows:
            windows.append(key)
    if not windows:
        # 历史日期联合分析优先用全年口径做反事实背景；未来预测联合分析默认 forecast 口径
        primary = 'annual' if has_historical_date else ('forecast' if '峰值' in lowered or '高峰' in lowered else 'annual')
        windows = [primary]
    return windows[0], windows


def _is_external_policy_only(lowered: str) -> bool:
    has_external = any(m in lowered for m in _EXTERNAL_POLICY_MARKERS)
    has_local_target = any(k in lowered for k in (
        '城市脉搏', '本项目', '我们项目', '本系统', '巴拿马', 'panama', '数字孪生',
        '孪生', 'dt24', '分位数', 'lstm', '四窗口', '空调', '上传表格', '这份表', 'csv',
    ))
    return has_external and not has_local_target


def _is_project_domain_query(text: str, table_id: str | None = None) -> bool:
    if table_id:
        return True
    lowered = text.lower()
    if _is_external_policy_only(lowered):
        return False
    if any(term in lowered for term in _PROJECT_SIGNALS):
        return True
    if any(term in lowered for term in _ENERGY_POLICY_SIGNALS):
        return True
    if any(k in lowered for k in ('上传表格', '这份表格', '这份数据', '表格分析')):
        return True
    has_load_context = any(k in lowered for k in ('负荷', '用电', '电量', '孪生', '空调'))
    has_action = any(k in lowered for k in ('预测', '峰值', '高峰', '模拟', '构成', '分解', '模型', '指标', '对比', '比较', '回测', '历史'))
    return has_load_context and has_action


def analyze_domain_semantics(
    message: str,
    rt: Runtime | None = None,
    table_id: str | None = None,
) -> dict[str, object]:
    """解析能源领域六要素语义帧与参数校验结果；通用问题返回 domain_hit=False。"""
    text = str(message or '').strip()
    lowered = text.lower()
    if not text or not _is_project_domain_query(text, table_id=table_id):
        return {
            'domain_hit': False,
            'hints': [],
            'clarification': None,
            'hard_clarification': None,
            'horizon': None,
            'temperature_action': None,
            'scenarios': None,
            'window': None,
            'windows': [],
            'kind': None,
            'target_date': None,
            'semantic_frame': None,
        }

    dt_index = getattr(rt, 'datetime', None) if rt is not None else None
    cutoff = str(dt_index[-1])[:10] if dt_index is not None and len(dt_index) > 0 else DATA_END_DATE
    cutoff_dt = datetime.strptime(DATA_END_DATE, '%Y-%m-%d')
    start_dt = datetime.strptime(DATA_START_DATE, '%Y-%m-%d')

    hints: list[str] = []
    missing_params: list[str] = []
    unsupported_reasons: list[str] = []
    clarification: str | None = None
    hard_clarification: str | None = None

    # ---------- 对象识别 (Entity) ----------
    mentioned_cohorts = [c for c in _COHORT_NAMES if c in text]
    mentioned_devices = [d for d in _DEVICE_NAMES if d in text or d.replace('_', '') in text]
    if table_id or any(k in lowered for k in ('上传表格', '这份表格', '这份数据', 'csv', 'excel')):
        entity = f'用户上传负荷表格（table_id={table_id or "待上传"}）'
    elif mentioned_cohorts or mentioned_devices:
        parts = mentioned_cohorts + mentioned_devices
        entity = f'巴拿马电力负荷 · 重点关注对象：{"、".join(parts)}'
    elif any(k in lowered for k in ('知识图谱', '本体', '实体关系')):
        entity = '城市脉搏能源知识图谱（数据源-特征-模型-孪生-策略本体）'
    else:
        entity = '巴拿马全国小时级电力负荷（CND 遥测 + 演化数字孪生）'

    # ---------- 时间识别 (Time) ----------
    is_replay_query = (
        any(k in lowered for k in _REPLAY_SIGNALS)
        and not any(k in lowered for k in _FUTURE_FORECAST_SIGNALS)
    )
    target_date = _extract_date(text)
    horizon_info = None
    time_mode = 'unspecified'
    date_classification = None  # 'historical' | 'near_future' | 'out_of_range'
    if target_date:
        target_dt = datetime.strptime(target_date, '%Y-%m-%d')
        if start_dt <= target_dt <= cutoff_dt:
            date_classification = 'historical'
            time_mode = 'historical_date'
            hints.append(
                f'历史指定日期识别：{target_date}（位于项目数据集 {DATA_START_DATE}~{DATA_END_DATE} 内）。'
                '应区分【实测/2020H1回测】（inspect_historical_load）与【孪生模拟】（explain_twin），不可混同为未来预测。'
            )
        elif cutoff_dt < target_dt <= cutoff_dt + timedelta(days=7):
            date_classification = 'near_future'
            time_mode = 'future_horizon'
            hours_needed = int(((target_dt + timedelta(days=1)) - cutoff_dt).total_seconds() // 3600)
            horizon_info = {'hours': hours_needed, 'explicit': True, 'error': None}
            hints.append(
                f'末端外推目标日期：{target_date}（距离截止日 {DATA_END_DATE} 共 {hours_needed} 小时，属于末端外推演示）。'
            )
        else:
            date_classification = 'out_of_range'
            time_mode = 'out_of_range'
            msg = (
                f'指定日期 {target_date} 超出本系统支持的数据与外推范围（历史实测/孪生仅覆盖 '
                f'{DATA_START_DATE} 至 {DATA_END_DATE}，外推仅支持截止日后 1–{MAX_FORECAST_HOURS} 小时）。'
                f'可改查历史日期（如 2020-06-22 或 2020-02-19）或数据集末端后 24–168 小时。'
            )
            unsupported_reasons.append(msg)
            hints.append(f'日期越界拦截：{msg}')
    elif is_replay_query:
        time_mode = 'historical_replay'
        hints.append(
            '负荷变化期 48 天独立历史回放查询（2020-03-26 至 2020-05-12，1,152 小时）；'
            '该窗口为历史回放口径，非数据集末端未来外推，不应按 1–168h 外推上限拦截。'
        )
    elif any(k in lowered for k in ('预测', '未来', '明天', '后天', '下周', '外推', '走势', '高峰', '峰值')):
        horizon_info = parse_forecast_horizon(text)
        if horizon_info.get('error'):
            unsupported_reasons.append(str(horizon_info['error']))
            hints.append(f"时间范围超限：{horizon_info['error']} 请明确说明仅支持 1–{MAX_FORECAST_HOURS} 小时。")
        else:
            time_mode = 'future_horizon'
            if horizon_info.get('explicit'):
                hints.append(f"预测步长语义归一：horizon_hours={horizon_info['hours']}。")

    # ---------- 物理/能力边界校验 ----------
    for pat in _UNSUPPORTED_CONTROL_PATTERNS:
        if re.search(pat, lowered):
            unsupported_reasons.append(
                '本系统为只读分析与反事实仿真决策平台，不支持向真实电网、SCADA 或现场空调设备下发实时控制指令。'
            )
            break
    if any(k in lowered for k in ('实时天气', '现在气温', '今天巴拿马天气', '明天巴拿马天气', '真实天气')) and not table_id:
        unsupported_reasons.append(
            '系统未接入实时气象 API，无法查询当前或未来真实天气；数字孪生仅基于固定历史三城 ERA5 再分析气象剖面。'
        )

    # ---------- 任务识别 (Task) & 空调参数解析 (Params) ----------
    wants_kg = any(k in lowered for k in ('知识图谱', '图谱', '本体', '实体关系', '关系网'))
    has_explicit_action = bool(
        parse_temperature_scenarios(text)['deltas']
        or parse_temperature_scenarios(text)['include_shutdown']
        or parse_temperature_scenarios(text)['out_of_range']
        or any(k in lowered for k in ('模拟', '试算', '能省', '对比', '比较', '优化', '怎么节能'))
    )
    is_concept_only = (
        (wants_kg and not has_explicit_action)
        or (
            any(k in lowered for k in _CONCEPT_EXPLANATION_TRIGGERS)
            and not target_date
            and not any(k in lowered for k in ('对比', '比较', '调高', '调低', '设到', '设为', '试算', '查询', '查一下', '查 ', '分析一下', '综合分析'))
        )
    )
    wants_table = bool(table_id) or any(k in lowered for k in ('上传表格', '这份表格', '这份数据', '分析表格'))
    wants_peak = (not is_concept_only) and (not is_replay_query) and any(k in lowered for k in ('高峰', '峰值', '最高负荷', '预测', '走势', '回测', '对比实测'))
    wants_twin = (not is_concept_only) and any(k in lowered for k in ('孪生构成', '孪生分解', '孪生模拟构成', '构成', '分解', '人群', '设备', '谁在用', '孪生'))
    wants_sim = (not is_concept_only) and any(k in lowered for k in _SIMULATE_TRIGGERS)
    wants_metrics = any(k in lowered for k in ('可信', '准确', '精度', 'mape', 'mae', 'rmse', '覆盖率', '成绩单', '四窗口')) or (
        is_replay_query and any(k in lowered for k in ('口径', '区别', '对比', '城市脉搏数据库'))
    )
    wants_report = any(k in lowered for k in ('报告', '总结报告', '导出', '决策建议', '综合分析'))
    wants_project_kb = is_concept_only or is_replay_query or any(
        k in lowered for k in (
            '申报书', 'readme', '输入特征', '几维', '消融', '物理先验', '气候', '审计',
            '封控', '变化期', '峰值校正', '备用', '缺口', '回放', '20号', '23号', 'cqr', '补充实验',
        )
    )

    scenarios = parse_temperature_scenarios(text) if wants_sim else {
        'deltas': [], 'include_shutdown': False, 'is_multi_scenario': False,
        'out_of_range': [], 'single_action': None,
    }
    window, windows = _extract_sim_windows(lowered, has_historical_date=(date_classification == 'historical'))
    if time_mode == 'unspecified' and wants_sim:
        time_mode = 'season_window'
    kind = 'heat' if any(k in lowered for k in ('制热', '供暖', '采暖')) else 'cool'
    temp_action = scenarios.get('single_action')

    if wants_sim:
        if scenarios['out_of_range']:
            clarification = str(scenarios['out_of_range'][0])
            unsupported_reasons.append(clarification)
            hints.append(f'参数越界拦截：{clarification}')
        elif scenarios['deltas'] or scenarios['include_shutdown']:
            deltas_str = ', '.join(f'{d:+g}°C' for d in scenarios['deltas'])
            if scenarios['include_shutdown']:
                deltas_str = (deltas_str + ('、' if deltas_str else '') + '关闭全部空调')
            hints.append(
                f'策略参数语义归一：场景=[{deltas_str}]，基准 26°C，window={window}（windows={windows}），kind={kind}。'
            )
            # 对单情景保持与旧版 temp_action 一致
            if len(scenarios['deltas']) == 1 and not scenarios['include_shutdown']:
                temp_action = {
                    'mode': 'delta',
                    'delta': scenarios['deltas'][0],
                    'target': BASE_AC_TEMPERATURE + scenarios['deltas'][0],
                    'error': None,
                }
            elif scenarios['include_shutdown'] and not scenarios['deltas']:
                temp_action = {'mode': 'shutdown', 'delta': None, 'target': None, 'error': None}
        else:
            wants_explicit_sim = (
                '模拟' in lowered or '试算' in lowered or '能省' in lowered
                or any(k in lowered for k in ('优化', '策略', '怎么节能', '对比', '比较', '阈值'))
            )
            is_static_project_note = any(k in lowered for k in ('为什么', '数据剖面', '口径', '申报书'))
            if wants_explicit_sim and not is_static_project_note:
                missing_params.append('空调阈值调整幅度（-3°C 至 +4°C，或目标温度 23°C–30°C，或关闭全部空调）')
                clarification = (
                    '缺少关键模拟参数：请明确空调阈值的调整方向和幅度（例如“调高 1°C”、“对比 +1°C 和 +2°C”、'
                    '“设为 28°C”或“关闭全部空调”），以及可选模拟窗口（未来 24h / 全年 / 6—8 月 / 12—2 月）。'
                )
                hints.append('参数缺失提醒：' + clarification)

    if any(k in lowered for k in ('上传表格', '这份表格', '这份数据', '分析表格')) and not table_id:
        missing_params.append('待分析的 CSV/Excel 负荷数据文件（请点击输入框下方“上传表格”按钮导入）')
        if not clarification:
            clarification = '检测到您希望分析新数据表格，请先点击输入框下方的「上传表格 (.csv)」上传数据文件，我将自动识别时间列与负荷列并输出统计图表与建议。'

    # 汇总任务标签与推荐工具流水线
    tasks: list[str] = []
    if wants_kg:
        tasks.append('knowledge_graph')
    if wants_table and table_id:
        tasks.append('tabular_analysis')
    if wants_peak or date_classification == 'historical':
        tasks.append('peak_lookup')
    if wants_twin:
        tasks.append('twin_decompose')
    if wants_sim and (scenarios['deltas'] or scenarios['include_shutdown']):
        tasks.append('scenario_compare' if (scenarios['is_multi_scenario'] or len(windows) > 1) else 'policy_simulate')
    if wants_metrics:
        tasks.append('metrics_audit')
    if wants_project_kb:
        tasks.append('project_knowledge')
    if wants_report:
        tasks.append('report_generate')

    is_joint_scene = ('peak_lookup' in tasks and 'twin_decompose' in tasks and (
        'scenario_compare' in tasks or 'policy_simulate' in tasks or wants_sim
    ))
    if is_joint_scene and 'joint_analysis' not in tasks:
        tasks.append('joint_analysis')
    if not tasks:
        tasks.append('project_knowledge')

    # 若存在明确不支持原因或缺关键参数，设置 hard_clarification
    if unsupported_reasons and not hard_clarification:
        hard_clarification = '以下请求参数或能力超出系统边界，暂不执行估计：\n- ' + '\n- '.join(unsupported_reasons)
    elif clarification:
        hard_clarification = clarification

    # 推荐工具编排（仅在无阻断错误时生成）
    pipeline: list[dict[str, object]] = []
    if not hard_clarification:
        if wants_kg:
            pipeline.append({'tool': 'query_energy_kg', 'args': {'query': text[:120], 'hops': 2}})
        if table_id:
            pipeline.append({'tool': 'analyze_uploaded_table', 'args': {'table_id': table_id, 'question': text[:120]}})
        if is_joint_scene and (scenarios['deltas'] or scenarios['include_shutdown']):
            pipeline.append({
                'tool': 'run_joint_energy_analysis',
                'args': {
                    'time_mode': 'historical_date' if date_classification == 'historical' else 'next24',
                    'date': target_date if date_classification == 'historical' else None,
                    'horizon_hours': int((horizon_info or {}).get('hours') or 24),
                    'deltas': scenarios['deltas'] or ([1.0] if not scenarios['include_shutdown'] else []),
                    'include_shutdown': bool(scenarios['include_shutdown']),
                    'sim_window': window,
                    'kind': kind,
                },
            })
        else:
            if date_classification == 'historical' and target_date:
                pipeline.append({'tool': 'inspect_historical_load', 'args': {'date': target_date}})
            elif 'peak_lookup' in tasks or ('twin_decompose' in tasks and not target_date):
                pipeline.append({'tool': 'forecast_load', 'args': {'horizon_hours': int((horizon_info or {}).get('hours') or 24)}})
            if 'twin_decompose' in tasks:
                if date_classification == 'historical' and target_date:
                    pipeline.append({'tool': 'explain_twin', 'args': {'mode': 'date', 'date': target_date}})
                else:
                    pipeline.append({'tool': 'explain_twin', 'args': {'mode': 'next24'}})
            if scenarios['deltas'] or scenarios['include_shutdown']:
                if scenarios['is_multi_scenario'] or len(windows) > 1:
                    pipeline.append({
                        'tool': 'compare_policy_scenarios',
                        'args': {
                            'deltas': scenarios['deltas'],
                            'window': window,
                            'windows': windows if len(windows) > 1 else None,
                            'kind': kind,
                            'include_shutdown': bool(scenarios['include_shutdown']),
                        },
                    })
                elif temp_action and temp_action.get('mode') == 'shutdown':
                    pipeline.append({'tool': 'simulate_policy', 'args': {'shutdown': True, 'window': window, 'kind': kind}})
                elif scenarios['deltas']:
                    pipeline.append({'tool': 'simulate_policy', 'args': {'delta': scenarios['deltas'][0], 'window': window, 'kind': kind}})
        if wants_metrics:
            pipeline.append({'tool': 'inspect_metrics', 'args': {}})
        if wants_project_kb and not wants_kg and (is_replay_query or not pipeline):
            pipeline.append({'tool': 'inspect_project_knowledge', 'args': {'topic': text[:150]}})

    if pipeline:
        hints.append('推荐工具调用流水线：' + ' -> '.join(step['tool'] for step in pipeline) + '。')
    hints.insert(
        0,
        f'项目时间边界：巴拿马数据集 {DATA_START_DATE} 至 {cutoff}（UTC-05:00）。'
        '输出必须显式区分【实测 actual】【预测 forecast】【模拟 simulation】，禁止混用口径或推算未计算的数字。',
    )

    frame = SemanticFrame(
        entity=entity,
        time={
            'mode': time_mode,
            'target_date': target_date,
            'horizon_hours': (horizon_info or {}).get('hours'),
            'sim_window': window,
            'sim_windows': windows,
        },
        task=tasks,
        params={
            'target_date': target_date,
            'horizon_hours': (horizon_info or {}).get('hours'),
            'deltas': scenarios['deltas'],
            'include_shutdown': bool(scenarios['include_shutdown']),
            'kind': kind,
            'sim_window': window,
            'sim_windows': windows,
            'table_id': table_id,
            'focus_cohorts': mentioned_cohorts,
            'focus_devices': mentioned_devices,
        },
        unit={'load': 'MW', 'share': '%', 'temperature': '°C', 'time': 'h'},
        constraints={
            'data_range': f'{DATA_START_DATE} ~ {DATA_END_DATE} (UTC-05:00)',
            'max_forecast_hours': MAX_FORECAST_HOURS,
            'ac_delta_range': f'{MIN_DELTA:+g}°C ~ {MAX_DELTA:+g}°C（基准 {BASE_AC_TEMPERATURE:g}°C）',
            'provenance_separation': '必须区分 实测 / 预测 / 模拟',
        },
        needs_clarification=bool(hard_clarification),
        clarification_question=hard_clarification or '',
        unsupported_reasons=unsupported_reasons,
        missing_params=missing_params,
        recommended_pipeline=pipeline,
    )

    return {
        'domain_hit': True,
        'hints': hints,
        'clarification': hard_clarification or clarification,
        'hard_clarification': hard_clarification,
        'horizon': horizon_info,
        'temperature_action': temp_action,
        'scenarios': scenarios,
        'window': window,
        'windows': windows,
        'kind': kind,
        'target_date': target_date,
        'date_classification': date_classification,
        'needs_clarification': bool(hard_clarification),
        'unsupported_reasons': unsupported_reasons,
        'missing_params': missing_params,
        'semantic_frame': frame.to_dict(),
    }


def build_semantic_contexts(
    message: str,
    rt: Runtime | None = None,
    table_id: str | None = None,
) -> list[str]:
    """供 ContextBuilder.external_system_contexts 使用的结构化语义中间层文本。"""
    analysis = analyze_domain_semantics(message, rt, table_id=table_id)
    if not analysis.get('domain_hit'):
        return []
    hints: list[str] = analysis['hints']  # type: ignore[assignment]
    frame = analysis.get('semantic_frame')
    compact_frame = ''
    if isinstance(frame, dict):
        slim = {
            '对象': frame.get('entity'),
            '时间': frame.get('time'),
            '任务': frame.get('task'),
            '参数': frame.get('params'),
            '单位': frame.get('unit'),
            '约束': frame.get('constraints'),
            '推荐调用': frame.get('recommended_pipeline'),
        }
        compact_frame = '\nSemanticFrame(JSON):\n' + json.dumps(slim, ensure_ascii=False)
    return [
        'Urban Pulse Semantic Layer v2（仅作用于城市脉搏/上传表格/能源本体任务，通用问答忽略此层）：\n'
        + '\n'.join(f'- {item}' for item in hints)
        + compact_frame
    ]
