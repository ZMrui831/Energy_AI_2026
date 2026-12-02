# -*- coding: utf-8 -*-
"""本地小模型助手：确定性路由 → 真实接口/固定口径 → 受校验的语言组织。

数字、日期、事实和安全边界不交给语言模型决定。所有敏感意图直接返回
确定性模板；仅非数字的说明性内容可使用 Qwen 组织语言。
"""
from __future__ import annotations

from datetime import datetime, timedelta
import os
import re
import threading

from .config import PROJECT_FACTS, QWEN_DIR
from .replay import get_replay_summary
from .intent_utils import MAX_FORECAST_HOURS, parse_forecast_horizon, parse_temperature_action
from .state import Runtime


SIMULATION_DISCLAIMER = PROJECT_FACTS['simulation']['disclaimer']
DATA_CUTOFF = PROJECT_FACTS['data_cutoff']
FORMAL = PROJECT_FACTS['formal_metrics']

SYSTEM_PROMPT = (
    "你是「城市脉搏助手」的语言组织器。你只能改写系统提供的已核验上下文，"
    "不得新增、修改或推导任何数字、日期、数据来源和项目能力。"
    "不得宣称实时天气、实时电网或未接入的能力。"
)


class ChatEngine:
    def __init__(self, rt: Runtime):
        self.rt = rt
        self._model = None
        self._tok = None
        self._ready = threading.Event()
        self._load_error = None
        threading.Thread(target=self._load_qwen, daemon=True).start()

    def _load_qwen(self):
        try:
            if not os.path.isdir(QWEN_DIR):
                self._load_error = '模型目录不存在'
                return
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            self._tok = AutoTokenizer.from_pretrained(QWEN_DIR, trust_remote_code=True)
            self._model = AutoModelForCausalLM.from_pretrained(
                QWEN_DIR, dtype=torch.float32, device_map='cpu', trust_remote_code=True)
            self._model.eval()
            self._ready.set()
        except Exception as exc:
            self._load_error = f'{type(exc).__name__}: {exc}'

    @property
    def qwen_ready(self):
        return self._ready.is_set()

    def _route(self, text: str) -> str:
        t = str(text or '').lower()
        if any(k in t for k in ('你好', '您好', 'hi', 'hello', '在吗', '介绍你')):
            return 'greeting'

        # 数据来源、精度和可信性先于“预测/未来”关键词。
        if any(k in t for k in ('数据来源', '数据从哪', '数据哪里', '数据集', '数据截止',
                                '截止日期', '训练数据', '气象数据来源', '数据剖面',
                                '为什么标', '审计', '气候数据', '温度列', '数据有问题')):
            return 'datasource'
        if any(k in t for k in ('准确率', '准不准', '预测准确', '预测精度', 'mape', 'mae', 'rmse',
                                'r²', 'r2', '误差多少', '模型精度')):
            return 'accuracy'
        if any(k in t for k in ('可信', '可靠', '值得信', '信任', '怎么验证', '可复现',
                                '核查', '数据口径', '依据是什么', '编的', '编造', '造假',
                                '假的', '虚构', '杜撰', '幻觉', '瞎编', '胡编')):
            return 'trust'
        if any(k in t for k in ('消融', '物理先验', '混合建模', '作用边界')):
            return 'ablation'
        if any(k in t for k in ('封控', '变化期', '峰值校正', '逐时备用', '区间备用', '均匀备用',
                                '模拟缺口', '缺口', '回放', '20号', '23号', 'cqr', '2019h2', '补充实验')):
            return 'replay'

        # 纯天气问题不得被“明天”抢进负荷预测。
        weather = any(k in t for k in ('天气', '气温', '温度', '降雨', '下雨', '风力', '湿度', '天气预报'))
        load_semantics = any(k in t for k in ('负荷', '用电', '电力', '高峰', '峰值', '预测模型'))
        if weather and not load_semantics:
            return 'weather'

        # “为什么某类人群贡献最高”是归因问题，不是泛化的模型原理题。
        if (any(k in t for k in ('为什么', '为啥', '原因')) and
                any(k in t for k in ('工业人口', '人群', '设备', '贡献最高', '谁在用'))):
            return 'dt'

        # 概念/解释类优先于“孪生/分解”关键词（“什么叫数字孪生”不应触发孪生分解）。
        # 放在 datasource/accuracy/trust 之后，避免“数据来源是什么”被概念题拦截。
        # 同时直接认领“输入/特征/几维/怎么工作”等无“是什么”前缀的架构类问法。
        if re.search(r'(什么叫|什么是|啥叫|是什么|介绍一下|介绍下|解释一下|怎么理解|'
                     r'区别|对比|为什么|为啥|而不是|怎么训练|怎么训|如何训练|'
                     r'怎么算|怎么回事|怎么工作|怎么运作|如何工作|工作原理|机制|'
                     r'怎么实现|输入|几维|特征|维度|多少维|怎么组成|组成部分|'
                     r'流程|框架|\bvs\b)', t):
            return 'architecture'

        # 分解/构成优先于模拟和预测。
        if any(k in t for k in ('分解', '人群', '设备', '占比', '构成', '孪生', '谁在用', '负荷来源')):
            return 'dt'
        temperature_action = parse_temperature_action(t)
        actionable_temperature = (temperature_action.get('mode') in ('delta', 'shutdown') or
                                  bool(temperature_action.get('error')))
        if actionable_temperature or any(k in t for k in ('节能', '省多少', '空调', '阈值', '调高', '调低',
                                            '开高', '开低', '调大', '调小', '干预', '需求响应', '能省')):
            return 'simulate'
        if any(k in t for k in ('覆盖', '区间', '置信', '概率', '不确定')):
            return 'coverage'
        if any(k in t for k in ('预测', '高峰', '几点', '明天', '后天', '负荷会', '走势', '曲线',
                                '未来', '什么时候最高', '用电量', '工作日', '周末')):
            return 'forecast'
        if any(k in t for k in ('架构', '系统原理', '双端', '怎么实现', '怎么工作', '流程', '框架')):
            return 'architecture'
        return 'unknown'

    def _forecast_reply(self, question: str) -> tuple[str, bool]:
        parsed = parse_forecast_horizon(question)
        if parsed['error']:
            return parsed['error'], True

        requested_date = self._extract_requested_date(question)
        hours = parsed['hours']
        end_time = self.rt.datetime[-1].to_pydatetime()
        if requested_date:
            target = datetime.strptime(requested_date, '%Y-%m-%d')
            if target.date() <= end_time.date():
                return (f'预测接口只支持 {DATA_CUTOFF} 数据末端之后的外推；'
                        '如需查看历史日期，请使用数字孪生历史切片。'), True
            hours_to_end = int(((target + timedelta(days=1)) - end_time).total_seconds() // 3600)
            if hours_to_end < 1 or hours_to_end > MAX_FORECAST_HOURS:
                return (f'目标日期 {requested_date} 超出系统 1–{MAX_FORECAST_HOURS} 小时外推范围；'
                        f'数据截止日期为 {DATA_CUTOFF}，本次不生成预测数字。'), True
            hours = hours_to_end

        from .forecast import predict_next24
        result = predict_next24(self.rt, hours)
        timestamps = result['timestamps']
        indices = list(range(len(timestamps)))
        scope = f'数据集末端后 {hours} 小时'
        if requested_date:
            indices = [i for i, stamp in enumerate(timestamps) if stamp.startswith(requested_date)]
            if not indices:
                return f'预测接口未返回 {requested_date} 的时点，本次不生成估计值。', True
            scope = requested_date
        peak_index = max(indices, key=lambda i: result['q50'][i])
        reply = (
            f'系统真实预测接口返回：{scope}的预测峰值为 '
            f'{result["q50"][peak_index]:.1f} MW，时刻 {timestamps[peak_index]}，'
            f'校准分位数区间为 {result["lo"][peak_index]:.1f}–{result["hi"][peak_index]:.1f} MW。'
        )
        lowered = question.lower()
        if '工作日' in lowered or '周末' in lowered:
            groups = {'工作日': [], '周末': []}
            for i in indices:
                stamp = datetime.strptime(timestamps[i], '%Y-%m-%d %H:%M')
                groups['周末' if stamp.weekday() >= 5 else '工作日'].append(float(result['q50'][i]))
            available = [f'{name}平均 {sum(values) / len(values):.1f} MW'
                         for name, values in groups.items() if values]
            reply += (' 按接口时间戳的 is_weekend 口径分组：' + '；'.join(available) + '。')
        reply += (f' 数据截止日期为 {DATA_CUTOFF}；未来气象沿用最近 24 小时的持续性假设，'
                  '这是历史数据末端外推，不是现实世界实时预测。')
        return reply, False

    @staticmethod
    def _extract_requested_date(question: str) -> str | None:
        found = re.search(r'(20\d{2})[-/.年](\d{1,2})[-/.月](\d{1,2})日?', question)
        if not found:
            return None
        value = f'{int(found.group(1)):04d}-{int(found.group(2)):02d}-{int(found.group(3)):02d}'
        try:
            datetime.strptime(value, '%Y-%m-%d')
        except ValueError:
            return None
        return value

    def _simulate_reply(self, question: str) -> tuple[str, bool]:
        action = parse_temperature_action(question)
        if action['error']:
            return action['error'], True
        if action['mode'] == 'unknown':
            return ('请明确空调阈值的调整方向和幅度，例如“制冷阈值调高一度”、'
                    '“设为 28°C”或“关闭全部空调”；参数不明确时不执行模拟。'), True
        lowered = question.lower()
        window = ('high' if any(k in lowered for k in ('高温季', '夏季', '夏天', '暑期', '高温',
                                                       '6-8月', '6–8月')) else
                  'winter' if any(k in lowered for k in ('12-2月', '12–2月', '冬季', '冬天')) else
                  'forecast' if any(k in lowered for k in ('未来', '明天', '24小时')) else 'annual')
        kind = 'heat' if any(k in lowered for k in ('制热', '供暖', '采暖')) else 'cool'
        from .simulate import simulate
        if action['mode'] == 'shutdown':
            result = simulate(self.rt, window=window, kind=kind, shutdown=True)
            action_text = '关闭全部空调负荷'
        else:
            result = simulate(self.rt, delta=action['delta'], window=window, kind=kind)
            direction = '调高' if action['delta'] >= 0 else '调低'
            system = '制热' if kind == 'heat' else '制冷'
            action_text = (f'{system}阈值{direction}{abs(action["delta"]):g}°C'
                           f'（目标 {action["target"]:g}°C）')
        if result['savings_mw'] < 0:
            change_text = (f'平均多耗电 {abs(result["savings_mw"]):.1f} MW'
                           f'（{abs(result["savings_pct"]):.1f}%）')
            peak_text = f'最大单小时增负荷 {result["peak_savings_mw"]:.1f} MW'
        else:
            change_text = (f'平均减少负荷 {result["savings_mw"]:.1f} MW'
                           f'（{result["savings_pct"]:.1f}%）')
            peak_text = f'最大单小时减负荷 {result["peak_savings_mw"]:.1f} MW'
        reply = (f'数字孪生引擎计算：{action_text}时，{result["window_label"]}{change_text}，'
                 f'{peak_text}。')
        # “+1°C 能省多少”默认同时交付申报书使用的全年与高温季两套窗口口径。
        if (window == 'annual' and kind == 'cool' and action.get('mode') == 'delta' and
                abs(float(action['delta']) - 1.0) < 1e-9):
            high = simulate(self.rt, delta=1.0, window='high', kind='cool')
            reply += (f' 高温季（6–8 月）平均减少负荷 {high["savings_mw"]:.1f} MW'
                      f'（{high["savings_pct"]:.1f}%）。')
        return reply + f' {SIMULATION_DISCLAIMER}。', False

    def _dt_reply(self, question: str = '') -> str:
        from .dt_api import decomposition
        result = decomposition(self.rt, mode='next24')
        # 孪生构成默认对齐预测总负荷峰值时刻，与预测页/Agent 归因保持一致；
        # 只有预测峰值不在孪生窗口时才回退到孪生窗口自身峰值。
        peak_time = None
        try:
            from .forecast import predict_next24
            fc = predict_next24(self.rt, 24)
            pt = fc['peak']['time']
            if pt in result['timestamps']:
                peak_time = pt
        except Exception:
            peak_time = None
        if peak_time:
            peak_index = result['timestamps'].index(peak_time)
        else:
            peak_index = max(range(len(result['total_scaled'])),
                             key=lambda i: result['total_scaled'][i])
        cohorts = sorted(
            ((name, float(result['cohort_series'][name][peak_index])) for name in result['cohorts']),
            key=lambda item: item[1], reverse=True)
        devices = sorted(
            ((name, float(result['device_series'][name][peak_index])) for name in result['devices']),
            key=lambda item: item[1], reverse=True)
        show_all = any(k in question.lower() for k in ('哪些', '构成', '全部', '明细', '所有'))
        selected_cohorts = cohorts if show_all else cohorts[:3]
        selected_devices = devices if show_all else devices[:3]
        detail_label = '完整构成' if show_all else '构成前三'
        cohort_text = '、'.join(f'{name} {value:.1f} MW' for name, value in selected_cohorts)
        device_text = '、'.join(f'{name} {value:.1f} MW' for name, value in selected_devices)
        total = max(float(result['total_scaled'][peak_index]), 1e-9)
        share = cohorts[0][1] / total * 100
        reason = ''
        if any(k in question.lower() for k in ('为什么', '为啥', '原因')):
            reason = (f' 这是该时刻作息状态和设备开启概率共同聚合的结果；若针对工业人口干预，'
                      f'应先从工业设备负荷切入，不能因为总设备第一名是{devices[0][0]}就按人群占比直接下达空调削减。')
        return (f'结论：{result["timestamps"][peak_index]} 的孪生基线中，主要人群为 '
                f'{cohorts[0][0]} {cohorts[0][1]:.1f} MW（约 {share:.1f}%），'
                f'主要设备为 {devices[0][0]} {devices[0][1]:.1f} MW。{reason}\n'
                f'{detail_label}：人群—{cohort_text}；设备—{device_text}。\n'
                '边界：这些是数据剖面的解释性归因，不是可直接削减量；应先核查设备可调能力再模拟。')

    def _deterministic_reply(self, intent: str, question: str) -> tuple[str, bool]:
        t = question.lower()
        if intent == 'forecast':
            return self._forecast_reply(question)
        if intent == 'simulate':
            return self._simulate_reply(question)
        if intent == 'dt':
            return self._dt_reply(question), False
        if intent == 'weather':
            return (f'系统没有接入实时天气 API，不能查询当前或未来真实天气。'
                    '项目使用 Tocumen、Santiago、David 三城 ERA5 再分析气象，'
                    '但气象只用于数字孪生与策略模拟，不进入分位数 LSTM 输入。'), False
        if intent == 'datasource':
            dataset = PROJECT_FACTS['dataset']
            audit = PROJECT_FACTS['data_audit']
            return (f'数据地域为{dataset["country"]}：负荷来自{dataset["load_source"]}，'
                    f'共 {dataset["rows"]} 条小时级记录，时间范围 {dataset["period"]}，'
                    f'时区 {dataset["timezone"]}。数据发布于 {dataset["source"]}，'
                    f'DOI {dataset["doi"]}。气象使用{dataset["weather"]}；'
                    f'人口参数参考{dataset["population_source"]}；'
                    f'{audit["climate"]}。{audit["weather_role"]}。{audit["impact"]}'
                    '预测、孪生分解和干预结果可分别通过 '
                    '`/api/predict`、`/api/dt`、`/api/simulate` 复现核查。'), False
        if intent == 'trust':
            extra = ''
            if any(k in t for k in ('区间', '怎么算', '怎么来的', '校准', '置信')):
                extra = (f'独立复核区间覆盖率：2019H2 归一化 CQR 为 {FORMAL["cqr_2019h2_coverage"]:.2f}%，'
                         f'2020 48 天变化期滚动校准单侧 {FORMAL["coverage"]:.2f}%、双侧 {FORMAL["coverage_central"]:.2f}%。')
            return (f'业务数字来自本地预测、孪生和模拟工具的真实计算，不由语言模型编写或改写。'
                    f'可信性来自多窗口可复现链路：城市脉搏数据库四窗口演化孪生 MAPE 均值 '
                    f'{FORMAL["mape"]:.3f}%，无孪生基线 {FORMAL["baseline_mape"]:.3f}%；'
                    f'独立区间覆盖率经 2019H2 CQR（{FORMAL["cqr_2019h2_coverage"]:.2f}%）与 '
                    f'2020 48 天变化期滚动校准（单侧 {FORMAL["coverage"]:.2f}% / 双侧 {FORMAL["coverage_central"]:.2f}%）核验，'
                    f'归一化半宽 {FORMAL["half_width_min"]:.2f}–{FORMAL["half_width_max"]:.2f}。' + extra +
                    f'数据来自巴拿马 CND，截止 {DATA_CUTOFF}，不是实时电网；'
                    '预测、孪生、模拟和变化期回放可分别通过 /api/predict、/api/dt、/api/simulate、/api/replay 复现；'
                    f'节能数字均为“{SIMULATION_DISCLAIMER}”。'), False
        if intent == 'accuracy':
            extra = ''
            if any(k in t for k in ('区间', '怎么算', '怎么来的', '校准', '置信')):
                extra = (f'独立区间复核：2019H2 归一化 CQR 覆盖 {FORMAL["cqr_2019h2_coverage"]:.2f}%，'
                         f'2020 48 天变化期单侧校准 {FORMAL["coverage"]:.2f}%、双侧 {FORMAL["coverage_central"]:.2f}%。')
            return (f'城市脉搏数据库多窗口正式口径：无孪生 MAPE 均值 {FORMAL["baseline_mape"]:.3f}%，'
                    f'演化孪生 MAPE 均值 {FORMAL["mape"]:.3f}%；独立复核区间覆盖率为 2019H2 CQR '
                    f'{FORMAL["cqr_2019h2_coverage"]:.2f}%、2020 变化期 48 天单侧 {FORMAL["coverage"]:.2f}%（双侧 {FORMAL["coverage_central"]:.2f}%）。' + extra +
                    f'孪生相关性从 {FORMAL["static_corr"]:.4f} 提升到 {FORMAL["corr"]:.3f}。'
                    'XGBoost 基准 MAPE 为 1.53%，与本工作点预测表现相当；本工作额外提供校准概率区间与孪生解释。'), False
        if intent == 'coverage':
            return (f'经独立复核的 q0.1–q0.9 校准区间覆盖率：2019H2 独立归一化 CQR 为 {FORMAL["cqr_2019h2_coverage"]:.2f}%'
                    f'（平均宽度 {FORMAL["cqr_2019h2_width_mw"]:.2f} MW）；'
                    f'2020 负荷变化期 48 天（1,152 小时）滚动校准单侧覆盖 {FORMAL["coverage"]:.2f}%、双侧覆盖 {FORMAL["coverage_central"]:.2f}%。'
                    f'城市脉搏数据库归一化半宽为 {FORMAL["half_width_min"]:.2f}–{FORMAL["half_width_max"]:.2f}；'
                    '区间先由三分位数输出，再由 Split Conformal / 滚动顺序统计量在校准集上修正。'
                    '这些指标只描述历史评估，不代表现实实时预测。'), False
        if intent == 'replay':
            s = get_replay_summary()
            pm = s['point_metrics']
            ic = s['interval_coverage']
            rr = s['reserve_replay']
            st = rr['strategies']
            cqr = s['cqr_2019h2']
            return (f'补充实验（{s["start"][:10]} 至 {s["end_inclusive"][:10]}，{s["n_days"]} 天 / {s["n_hours"]} 小时负荷变化期历史回放）：'
                    f'点预测 MAPE 从 A 无孪生 {pm["no_twin_mw"]["mape_pct"]:.3f}% 降至 19 号 {pm["service_twin_mw"]["mape_pct"]:.3f}% 再降至 B（20 号峰值校正）{pm["peak20_mw"]["mape_pct"]:.3f}%；'
                    f'日峰值大小 MAE 从 {pm["no_twin_mw"]["peak_size_mae_mw"]:.2f} MW 降至 {pm["peak20_mw"]["peak_size_mae_mw"]:.2f} MW，峰值时刻偏差从 {pm["no_twin_mw"]["peak_time_error_h"]:.2f}h 降至 {pm["peak20_mw"]["peak_time_error_h"]:.2f}h。'
                    f'区间覆盖率方面，2019H2 独立归一化 CQR 为 {cqr["coverage_pct"]:.2f}%；48 天变化期滚动校准单侧 {ic["calibrated_one_sided"]["pct"]:.2f}%、双侧 {ic["calibrated_central"]["pct"]:.2f}%。'
                    f'在每日等预算（总计 {rr["shared_budget_mw_h"]:.2f} MW·h，上限 {rr["cap_mw"]} MW）逐时备用回放中，'
                    f'B（20号+均匀备用）模拟缺口 {st["B"]["gap_mwh"]:.2f} MWh（{st["B"]["gap_hours"]}h），'
                    f'C（同一20号+区间逐时备用）模拟缺口降至 {st["C"]["gap_mwh"]:.2f} MWh（{st["C"]["gap_hours"]}h），'
                    f'模拟缺口下降 {rr["b_to_c_gap_reduction_pct"]:.2f}%、多覆盖 {rr["b_to_c_extra_covered_hours"]} 小时。'
                    '注意：该 48 天回放与城市脉搏数据库四窗口（1.367%）为独立窗口口径，缺口为历史模拟值，可通过 `/api/replay` 核查。'), False
        if intent == 'ablation':
            from .project_knowledge import inspect_project_knowledge
            facts = inspect_project_knowledge('消融实验 物理先验')['summary']
            return (facts + '\n结论：演化孪生在多数窗口改善点预测，同时提供可解释性和干预模拟能力；'
                    '个别窗口应按成绩单如实披露。'), False
        if intent == 'architecture':
            # 按问法细分：模型输入/训练/为什么分位数/通用架构
            if any(k in t for k in ('输入', '几维', '特征', '维度', '多少维')):
                return ('工程基础特征为 15 维：日历 8 维 + 负荷动力学 7 维；加入演化孪生 '
                        'dt24 后形成 16 维特征向量，再拼接负荷上下文 1 维，因此部署模型每步输入 17 维。'
                        '“6 类人群×9 类设备”是解释性分解结构，不是模型输入特征。'
                        '模型一次输出 q0.1/q0.5/q0.9；三城 ERA5 气象仅进入孪生与模拟端，不进入 LSTM。'
                        f'数据截止 '
                        f'{DATA_CUTOFF}。'), False
            if any(k in t for k in ('训练', '怎么训', '如何训', '怎么学')):
                return ('主模型为两层分位数 LSTM：随机种子 42，hidden 96，batch 64，训练 30 epochs，'
                        '输入 17 维，输出 q0.1/q0.5/q0.9。'
                        f'城市脉搏数据库四窗口演化孪生 MAPE 均值 {FORMAL["mape"]:.3f}%；'
                        f'独立区间复核为 2019H2 CQR {FORMAL["cqr_2019h2_coverage"]:.2f}%、48 天变化期单侧 {FORMAL["coverage"]:.2f}%。'), False
            if any(k in t for k in ('为什么', '为啥', '而不是', '优势', '好处', '优点')):
                return ('分位数 LSTM 一次前向直接输出 0.1/0.5/0.9 三个分位数，天然给出'
                        '不确定性宽度，普通 LSTM 只输出点预测、区间需另靠'
                        '误差假设或滚动模拟外推。项目结合 CQR / 滚动顺序统计量校准，'
                        f'在 2019H2 独立复核实现 {FORMAL["cqr_2019h2_coverage"]:.2f}% 覆盖率、在 2020 48 天变化期实现 '
                        f'单侧 {FORMAL["coverage"]:.2f}%（双侧 {FORMAL["coverage_central"]:.2f}%）覆盖，点预测与区间一起交付，'
                        '这是负荷调度与逐时备用分配需要的关键信息。'), False
            cohorts = self.rt.cohorts
            return (f'数字孪生是物理系统的虚拟镜像：我们把城市用电从“人”出发建模——'
                    f'{cohorts[0]}、{cohorts[1]}、{cohorts[2]}、{cohorts[3]}、{cohorts[4]}、'
                    f'{cohorts[5]} 六类人群按作息状态机开启 {len(self.rt.devices)} 类设备，'
                    '自底向上聚合出负荷基线，回答“这个峰值是谁、用什么设备、在什么时间造成的”。'
                    '普通负荷预测主要回答“未来是多少”，数字孪生进一步回答“是谁、用什么设备、何时造成”。'
                    '“6 类人群×9 类设备”是解释性分解结构，不等于模型输入特征。'
                    '分位数 LSTM 是被动端模型：每时间步使用 17 维输入（负荷上下文、日历、负荷动力学和 dt24），一次输出 '
                    'q0.1/q0.5/q0.9。两者构成双端互补架构——'
                    f'被动端负责概率预测（演化孪生 MAPE 均值 {FORMAL["mape"]:.3f}%），主动端负责“解释清、能干预”'
                    '（人群×设备溯源 + 空调阈值模拟）。数据截止日期为 2020-06-27。'), False
        return '', False

    def answer(self, question: str) -> dict:
        from .safety import guard_user_request
        blocked = guard_user_request(question)
        if blocked:
            return self._result('safety', blocked['reply'], 'policy-guard')
        intent = self._route(question)
        if intent == 'greeting':
            return self._result(intent, '你好，我是城市脉搏负荷助手。可以查询历史负荷外推、人群与设备构成、空调阈值模拟和项目固定指标。', 'rule')
        if intent == 'unknown':
            return self._result(intent, '该问题超出本地助手的确定性能力范围。可以询问负荷外推、数字孪生构成、空调参数模拟、数据来源、准确性或可信性。', 'rule')

        deterministic, needs_input = self._deterministic_reply(intent, question)
        reply, mode = deterministic, 'deterministic'
        # trust/accuracy/datasource/weather 始终使用确定性回答；其他已接地回答可由
        # 本地模型润色：数字与日期必须完整保留，强制边界若缺失则自动追加而非整体回退
        # （避免回答“死板”，同时守住口径红线）。
        rewrite_intents = {'forecast', 'simulate', 'dt', 'coverage', 'ablation', 'architecture'}
        if self.qwen_ready and not needs_input and intent in rewrite_intents:
            try:
                candidate = self._qwen(question, deterministic)
                if self._rewrite_is_grounded(candidate, deterministic, intent):
                    reply, mode = self._append_mandatory(candidate, intent), 'qwen-grounded'
            except Exception:
                pass
        result = self._result(intent, reply, mode)
        result['needs_input'] = needs_input
        result['context'] = deterministic
        return result

    @staticmethod
    def _append_mandatory(candidate: str, intent: str) -> str:
        """强制边界缺失时自动追加，而不是丢弃润色结果。"""
        mandatory = {
            'forecast': ('不是现实世界实时预测',
                         '（该预测基于固定历史数据集末端外推，不是现实世界实时预测）'),
            'simulate': (SIMULATION_DISCLAIMER, f'【{SIMULATION_DISCLAIMER}】'),
            'weather': ('没有接入实时天气 API',
                        '（系统没有接入实时天气 API）'),
        }
        if intent not in mandatory:
            return candidate
        phrase, fallback = mandatory[intent]
        return candidate if phrase in candidate else (candidate + fallback).strip()

    @staticmethod
    def _rewrite_is_grounded(candidate: str, baseline: str, intent: str) -> bool:
        if not candidate or len(candidate) > 800:
            return False
        number_pattern = r'(?<![A-Za-z0-9_.])\d+(?:\.\d+)?'
        source_numbers = [float(item) for item in re.findall(number_pattern, baseline)]
        candidate_numbers = [float(item) for item in re.findall(number_pattern, candidate)]
        same = lambda left, right: abs(left - right) <= max(1e-6, abs(right) * 1e-6)
        if (any(not any(same(value, allowed) for allowed in source_numbers)
                for value in candidate_numbers) or
                any(not any(same(required, value) for value in candidate_numbers)
                    for required in source_numbers)):
            return False
        dates = re.findall(r'20\d{2}-\d{2}-\d{2}', baseline)
        if any(date not in candidate for date in dates):
            return False
        if intent == 'simulate' and SIMULATION_DISCLAIMER in baseline and SIMULATION_DISCLAIMER not in candidate:
            return False
        return True

    def _result(self, intent: str, reply: str, mode: str) -> dict:
        return {
            'intent': intent,
            'reply': reply,
            'mode': mode,
            'model_status': ('Qwen2.5-0.5B-Instruct · 敏感事实已锁定'
                             if self.qwen_ready else
                             ('确定性回答 · ' + self._load_error if self._load_error
                              else '确定性回答 · Qwen 加载中')),
        }

    def _qwen(self, question: str, context: str) -> str:
        """只改写已核验上下文；调用方负责数字、日期与边界完整性校验。"""
        import torch
        messages = [
            {'role': 'system', 'content': SYSTEM_PROMPT},
            {'role': 'user', 'content': (f'请用自然、简洁的中文回答用户问题，可适当调整语气和'
                                          f'句式，但必须原样保留[已核验上下文]中的全部数字、'
                                          f'日期和单位，禁止新增任何事实或结论。\n\n'
                                          f'[已核验上下文]\n{context}\n\n[用户问题]\n{question}')},
        ]
        text = self._tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self._tok(text, return_tensors='pt')
        with torch.no_grad():
            output = self._model.generate(
                **inputs, max_new_tokens=200, do_sample=False,
                pad_token_id=self._tok.pad_token_id or self._tok.eos_token_id)
        generated = output[0][inputs['input_ids'].shape[1]:]
        return self._tok.decode(generated, skip_special_tokens=True).strip()[:500]


def get_chat_engine(rt: Runtime) -> ChatEngine:
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = ChatEngine(rt)
    return _ENGINE


_ENGINE = None
