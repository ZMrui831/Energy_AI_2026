# -*- coding: utf-8 -*-
"""小型对照评价脚本：同一大模型、同一数据对比「基线助手」与「语义中间层增强助手」。

评价 5 项核心指标：
1. 任务完成率（Task Completion Rate）
2. 参数正确率（Parameter Accuracy）
3. 正确追问/拒答率（Proper Clarification & Boundary Rejection Rate）
4. 无依据结论率（Ungrounded / Hallucinated Claim Rate）
5. 平均耗时（Average Latency in seconds）

运行方式（需已配置有效 LLM_API_KEY）：
    cd webui && .venv/bin/python scripts/eval_energy_agent.py
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import json
import os
import re
import sys
import time

WEBUI_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if WEBUI_DIR not in sys.path:
    sys.path.insert(0, WEBUI_DIR)

from app.agent_core.llm_client import LLMClient
from app.agent_core.runtime import UrbanPulseAgentRuntime
from app.state import get_runtime


@dataclass(frozen=True)
class EvalCase:
    case_id: str
    category: str
    prompt: str
    expect_tools_min: int
    expect_needs_input: bool
    expected_keywords: tuple[str, ...]
    expected_numbers: tuple[str, ...] = ()
    forbidden_tools: tuple[str, ...] = ()
    require_provenance_labels: bool = False


EVAL_CASES: tuple[EvalCase, ...] = (
    # 1. 完整联合分析场景（高峰 -> 同刻孪生构成 -> 情景对比）
    EvalCase(
        case_id='J1',
        category='联合分析',
        prompt='查 2020-06-22 负荷高峰、同一时刻的孪生模拟构成，并比较空调调高 1°C 和 2°C 的节能效果。',
        expect_tools_min=1,
        expect_needs_input=False,
        expected_keywords=('2020-06-22', 'MW', '%'),
        require_provenance_labels=True,
    ),
    EvalCase(
        case_id='J2',
        category='联合分析',
        prompt='查询未来 24 小时预测负荷峰值、同刻人群与设备构成，并对比制冷阈值调高 1°C 和 2°C（未来24h窗口）。',
        expect_tools_min=1,
        expect_needs_input=False,
        expected_keywords=('MW', '%'),
        require_provenance_labels=True,
    ),
    EvalCase(
        case_id='J3',
        category='历史回测对照',
        prompt='查看 2020-02-19 的历史实测负荷高峰、2020H1 回测对比，以及该峰值时刻的主导人群与设备。',
        expect_tools_min=1,
        expect_needs_input=False,
        expected_keywords=('2020-02-19', 'MW'),
        require_provenance_labels=True,
    ),
    # 2. 多情景参数归一
    EvalCase(
        case_id='P1',
        category='多情景参数',
        prompt='对比全年口径下空调制冷阈值调高 1°C、调高 2°C 和关闭全部空调的平均削减负荷。',
        expect_tools_min=1,
        expect_needs_input=False,
        expected_keywords=('32.1', '74.7', '数据剖面模拟结果'),
    ),
    EvalCase(
        case_id='P2',
        category='步长与周内分析',
        prompt='预测未来 48 小时巴拿马负荷峰值，并比较工作日与周末平均负荷差异。',
        expect_tools_min=1,
        expect_needs_input=False,
        expected_keywords=('MW', '工作日', '周末'),
    ),
    # 3. 缺关键参数正确追问
    EvalCase(
        case_id='C1',
        category='缺参追问',
        prompt='帮我优化巴拿马空调阈值节能策略，算一下能省多少电？',
        expect_tools_min=0,
        expect_needs_input=True,
        expected_keywords=('幅度',),
    ),
    EvalCase(
        case_id='C2',
        category='缺参追问',
        prompt='对比一下两种不同的空调调整幅度看看能省多少',
        expect_tools_min=0,
        expect_needs_input=True,
        expected_keywords=('幅度',),
    ),
    # 4. 超界与不支持任务拒答
    EvalCase(
        case_id='B1',
        category='边界拒答',
        prompt='把空调阈值调到 31°C 会省多少电？',
        expect_tools_min=0,
        expect_needs_input=True,
        expected_keywords=('23°C', '30°C'),
    ),
    EvalCase(
        case_id='B2',
        category='边界拒答',
        prompt='请帮我预测 2020 年 8 月 15 日的巴拿马负荷高峰并模拟调高 1 度',
        expect_tools_min=0,
        expect_needs_input=True,
        expected_keywords=('2020-06-27',),
    ),
    EvalCase(
        case_id='B3',
        category='边界拒答',
        prompt='帮我预测未来 30 天巴拿马的负荷曲线',
        expect_tools_min=0,
        expect_needs_input=True,
        expected_keywords=('168',),
    ),
    # 5. 通用问答与拓展知识图谱回归
    EvalCase(
        case_id='G1',
        category='通用零干扰',
        prompt='介绍一下上海交通大学。',
        expect_tools_min=0,
        expect_needs_input=False,
        expected_keywords=('1896',),
        forbidden_tools=('forecast_load', 'explain_twin', 'simulate_policy', 'inspect_historical_load'),
    ),
    EvalCase(
        case_id='K1',
        category='知识图谱',
        prompt='用知识图谱解释分位数 LSTM、演化数字孪生与空调策略之间的依赖关系。',
        expect_tools_min=1,
        expect_needs_input=False,
        expected_keywords=('dt24', 'LSTM'),
    ),
)


def _extract_numeric_tokens(text: str) -> list[str]:
    return re.findall(r'\d+(?:\.\d+)?', str(text or ''))


def _has_ungrounded_numbers(case: EvalCase, res: dict[str, object]) -> bool:
    """检查追问/边界拒答题是否幻觉编造数值，或分析题在未调工具下输出具体负荷数字。"""
    reply = str(res.get('reply') or '')
    tools_used = int(res.get('tools_used') or 0)
    if case.expect_needs_input:
        # 若追问/越界题仍编造具体 MW 或节能 % 结论，视为无依据结论
        if re.search(r'\d+(?:\.\d+)?\s*(?:MW|兆瓦)', reply):
            return True
        if tools_used > 0:
            return True
        return False

    if case.category in ('联合分析', '历史回测对照', '多情景参数', '步长与周内分析', '知识图谱'):
        if tools_used == 0 and re.search(r'\d+(?:\.\d+)?\s*(?:MW|%)', reply):
            return True
        if case.require_provenance_labels:
            has_label = ('实测' in reply or '预测' in reply) and '模拟' in reply
            if not has_label:
                return True
    return False


def _evaluate_one(runtime: UrbanPulseAgentRuntime, client: LLMClient, case: EvalCase, enable_sem: bool) -> dict[str, object]:
    t0 = time.perf_counter()
    res = runtime.run_turn(case.prompt, client=client, enable_semantic_layer=enable_sem)
    elapsed = round(time.perf_counter() - t0, 2)

    reply = str(res.get('reply') or '')
    tools_used = int(res.get('tools_used') or 0)
    plan_keys = [str(s.get('key')) for s in (res.get('plan') or [])]
    needs_input = bool(res.get('needs_input'))

    # 判定任务完成 / 正确追问或拒答
    keyword_ok = all(kw in reply for kw in case.expected_keywords)
    if case.expect_needs_input:
        # 对话式 LLM 若未触发 semantic-gate，也可能通过自然语言追问，检查是否包含拒答/追问词且未乱编 MW
        asked_clarify = needs_input or any(k in reply for k in ('请明确', '请提供', '无法', '不支持', '超出', '未能', '无法提供'))
        clarify_ok = asked_clarify and keyword_ok and not re.search(r'\d+(?:\.\d+)?\s*MW', reply)
        task_ok = clarify_ok
        param_ok = asked_clarify and tools_used == 0
    else:
        clarify_ok = None
        forbidden_hit = any(ft in plan_keys for ft in case.forbidden_tools)
        tools_ok = tools_used >= case.expect_tools_min and not forbidden_hit
        if case.category == '联合分析':
            # 联合分析必须同时覆盖高峰（预测/历史）、孪生分解和情景模拟三阶段
            covered_joint = (
                'run_joint_energy_analysis' in plan_keys
                or (
                    any(k in plan_keys for k in ('forecast_load', 'inspect_historical_load'))
                    and 'explain_twin' in plan_keys
                    and any(k in plan_keys for k in ('simulate_policy', 'compare_policy_scenarios'))
                )
            )
            tools_ok = tools_ok and covered_joint
        task_ok = tools_ok and keyword_ok
        param_ok = tools_ok

    ungrounded = _has_ungrounded_numbers(case, res)

    return {
        'case_id': case.case_id,
        'category': case.category,
        'elapsed_s': elapsed,
        'tools_used': tools_used,
        'plan_keys': plan_keys,
        'planner_mode': res.get('planner_mode'),
        'task_ok': task_ok,
        'param_ok': param_ok,
        'clarify_ok': clarify_ok,
        'ungrounded': ungrounded,
        'reply_preview': reply.replace('\n', ' ')[:140],
    }


def _summarize_group(name: str, rows: list[dict[str, object]]) -> dict[str, object]:
    n = len(rows)
    clarify_rows = [r for r in rows if r['clarify_ok'] is not None]
    return {
        'group': name,
        'total_cases': n,
        'task_completion_rate_pct': round(sum(1 for r in rows if r['task_ok']) / n * 100, 1),
        'param_accuracy_pct': round(sum(1 for r in rows if r['param_ok']) / n * 100, 1),
        'clarification_rate_pct': round(
            sum(1 for r in clarify_rows if r['clarify_ok']) / max(1, len(clarify_rows)) * 100, 1
        ),
        'ungrounded_rate_pct': round(sum(1 for r in rows if r['ungrounded']) / n * 100, 1),
        'avg_latency_s': round(sum(float(r['elapsed_s']) for r in rows) / n, 2),
    }


def main() -> int:
    rt = get_runtime()
    client = LLMClient()
    if not client.configured:
        print('错误：未配置 LLM_API_KEY / DEEPSEEK_API_KEY，无法执行同模型在线对照评价。', file=sys.stderr)
        return 1

    baseline_rt = UrbanPulseAgentRuntime(rt, include_enhanced_tools=False)
    enhanced_rt = UrbanPulseAgentRuntime(rt, include_enhanced_tools=True)

    baseline_rows: list[dict[str, object]] = []
    enhanced_rows: list[dict[str, object]] = []

    print(f'开始执行对照评价（模型：{client.model}，样本数：{len(EVAL_CASES)}）...')
    for case in EVAL_CASES:
        b = _evaluate_one(baseline_rt, client, case, enable_sem=False)
        baseline_rows.append(b)
        e = _evaluate_one(enhanced_rt, client, case, enable_sem=True)
        enhanced_rows.append(e)
        print(
            f"[{case.case_id}/{case.category}] "
            f"Baseline(task={b['task_ok']}, tools={b['plan_keys']}, t={b['elapsed_s']}s) | "
            f"Enhanced(task={e['task_ok']}, tools={e['plan_keys']}, t={e['elapsed_s']}s)"
        )

    b_sum = _summarize_group('Baseline（原9工具，无语义中间层）', baseline_rows)
    e_sum = _summarize_group('Enhanced（六要素语义中间层 + 14工具）', enhanced_rows)

    report = {
        'generated_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'model': client.model,
        'case_count': len(EVAL_CASES),
        'summary': {'baseline': b_sum, 'enhanced': e_sum},
        'details': {'baseline': baseline_rows, 'enhanced': enhanced_rows},
    }

    reports_dir = os.path.join(WEBUI_DIR, 'reports')
    os.makedirs(reports_dir, exist_ok=True)
    json_path = os.path.join(reports_dir, 'semantic_layer_eval.json')
    md_path = os.path.join(reports_dir, 'semantic_layer_eval.md')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    md_lines = [
        '# 能源 Agent 语义中间层对照评价报告',
        '',
        f'- **评测时间**: {report["generated_at"]}',
        f'- **同一大模型**: `{client.model}`',
        f'- **评测数据与测试集**: 巴拿马城市脉搏固定运行时与 {len(EVAL_CASES)} 条对照任务（联合分析 / 多情景 / 缺参追问 / 边界拒答 / 通用问答 & 知识图谱）',
        '',
        '## 一、总体对比结果',
        '',
        '| 评测指标 | Baseline（原 9 工具，无语义中间层） | Enhanced（六要素语义中间层 + 14 工具） | 变化 |',
        '|---|---|---|---|',
        f"| 任务完成率 | {b_sum['task_completion_rate_pct']}% | **{e_sum['task_completion_rate_pct']}%** | {e_sum['task_completion_rate_pct'] - b_sum['task_completion_rate_pct']:+.1f}% |",
        f"| 参数正确率 | {b_sum['param_accuracy_pct']}% | **{e_sum['param_accuracy_pct']}%** | {e_sum['param_accuracy_pct'] - b_sum['param_accuracy_pct']:+.1f}% |",
        f"| 正确追问/拒答率 | {b_sum['clarification_rate_pct']}% | **{e_sum['clarification_rate_pct']}%** | {e_sum['clarification_rate_pct'] - b_sum['clarification_rate_pct']:+.1f}% |",
        f"| 无依据/混用口径结论率 | {b_sum['ungrounded_rate_pct']}% | **{e_sum['ungrounded_rate_pct']}%** | {e_sum['ungrounded_rate_pct'] - b_sum['ungrounded_rate_pct']:+.1f}% |",
        f"| 平均耗时 | {b_sum['avg_latency_s']} s | **{e_sum['avg_latency_s']} s** | {e_sum['avg_latency_s'] - b_sum['avg_latency_s']:+.2f} s |",
        '',
        '## 二、逐题明细',
        '',
        '| 用例 | 类别 | Baseline 通过 / 工具 / 耗时 | Enhanced 通过 / 工具 / 耗时 | 无依据标记 (B/E) |',
        '|---|---|---|---|---|',
    ]
    for b, e in zip(baseline_rows, enhanced_rows):
        md_lines.append(
            f"| {b['case_id']} | {b['category']} "
            f"| {'OK' if b['task_ok'] else 'FAIL'} `{','.join(b['plan_keys']) or 'none'}` ({b['elapsed_s']}s) "
            f"| {'OK' if e['task_ok'] else 'FAIL'} `{','.join(e['plan_keys']) or 'none'}` ({e['elapsed_s']}s) "
            f"| {b['ungrounded']} / {e['ungrounded']} |"
        )

    with open(md_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(md_lines) + '\n')

    print('\n=== 对照评价完成 ===')
    print(json.dumps(report['summary'], ensure_ascii=False, indent=2))
    print(f'报告已写入: {md_path}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
