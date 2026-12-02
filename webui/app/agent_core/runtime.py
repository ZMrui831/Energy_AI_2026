# -*- coding: utf-8 -*-
"""城市脉搏通用 Agent 运行时（集成多轮工具调用与六要素语义中间层）。"""

from __future__ import annotations

from datetime import datetime
import json
import queue
import re
import threading
import uuid
from typing import Iterator

from ..config import ENERGY_WEB_ENABLED, LLM_MODEL, TAVILY_API_KEY
from ..intent_utils import parse_forecast_horizon
from ..safety import guard_user_request
from ..state import Runtime
from .context_builder import ContextBuilder
from .data_contract import deduplicate_provenances
from .llm_client import LLMClient, LLMClientError
from .protocol import (
    FinalPayload,
    ProtocolError,
    ToolCall,
    ToolCallsPayload,
    build_tool_results_message,
    parse_model_output,
)
from .semantic_layer import analyze_domain_semantics, build_semantic_contexts
from .tools_registry import ToolExecutionResult, ToolRegistry, build_urban_pulse_tool_registry


MAX_TOOL_ROUNDS = 6


def _sanitize_history(history: list[dict] | None) -> list[dict[str, str]]:
    safe: list[dict[str, str]] = []
    for item in (history or [])[-12:]:
        if not isinstance(item, dict) or item.get('role') not in ('user', 'assistant'):
            continue
        content = str(item.get('content') or item.get('text') or '').strip()
        if content:
            safe.append({'role': item['role'], 'content': content[:4000]})
    return safe


def _plan_step_from_result(step_id: int, res: ToolExecutionResult, registry: ToolRegistry) -> dict[str, object]:
    defn = registry.get_definition(res.tool)
    label = (defn.label if defn and defn.label else res.tool)
    endpoint = (defn.endpoint if defn and defn.endpoint else res.tool.upper())
    payload = res.payload if isinstance(res.payload, dict) else {}
    return {
        'id': step_id,
        'key': res.tool,
        'label': label,
        'tool': endpoint,
        'status': 'completed' if res.ok else 'failed',
        'duration_ms': res.duration_ms,
        'evidence': payload.get('evidence', {}),
        'summary': payload.get('summary', '') or (res.output[:240] if res.ok else ''),
        'boundary': payload.get('boundary', ''),
        'error': None if res.ok else res.error,
    }


def _collect_tool_artifacts(res: ToolExecutionResult, shared: dict[str, object]) -> None:
    if not res.ok or not isinstance(res.payload, dict):
        return
    provs = shared.setdefault('provenances', [])
    assert isinstance(provs, list)
    single_prov = res.payload.get('provenance')
    if isinstance(single_prov, dict):
        provs.append(single_prov)
    many_provs = res.payload.get('provenances')
    if isinstance(many_provs, list):
        for p in many_provs:
            if isinstance(p, dict):
                provs.append(p)

    charts = shared.setdefault('charts', [])
    assert isinstance(charts, list)
    single_chart = res.payload.get('chart_spec')
    if isinstance(single_chart, dict):
        _append_chart_unique(charts, single_chart)
    many_charts = res.payload.get('charts')
    if isinstance(many_charts, list):
        for c in many_charts:
            if isinstance(c, dict):
                _append_chart_unique(charts, c)


def _append_chart_unique(charts: list[dict[str, object]], chart: dict[str, object]) -> None:
    cid = str(chart.get('id') or '')
    if cid and any(str(existing.get('id') or '') == cid for existing in charts):
        return
    charts.append(chart)


def _build_analysis_report(
    *,
    message: str,
    reply: str,
    semantic_frame: dict[str, object] | None,
    provenances: list[dict[str, str]],
    plan: list[dict[str, object]],
) -> str | None:
    """仅为调用了本地能源/表格/图谱工具的领域任务生成可导出 Markdown 分析报告。"""
    completed = [s for s in plan if s.get('status') == 'completed']
    if not semantic_frame or not completed:
        return None
    stamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    lines = [
        '# 城市脉搏 · 可溯源能源分析报告',
        '',
        f'- **生成时间**: {stamp}',
        f'- **分析问题**: {message.strip()}',
        '',
        '## 一、语义解析摘要（六要素中间层）',
        '',
        '| 要素 | 解析结果 |',
        '|---|---|',
        f"| 分析对象 | {semantic_frame.get('entity', '—')} |",
        f"| 时间口径 | {json.dumps(semantic_frame.get('time', {}), ensure_ascii=False)} |",
        f"| 任务链 | {', '.join(semantic_frame.get('task', []) or [])} |",
        f"| 关键参数 | {json.dumps(semantic_frame.get('params', {}), ensure_ascii=False)} |",
        f"| 物理单位 | {json.dumps(semantic_frame.get('unit', {}), ensure_ascii=False)} |",
        f"| 约束声明 | {json.dumps(semantic_frame.get('constraints', {}), ensure_ascii=False)} |",
        '',
    ]
    if provenances:
        lines.extend([
            '## 二、数据口径核验（实测 / 预测 / 模拟隔离）',
            '',
            '| 口径类型 | 工具 | 时间范围 | 单位 | 模型版本 | 数据来源 | 边界声明 |',
            '|---|---|---|---|---|---|---|',
        ])
        for p in provenances:
            lines.append(
                f"| {p.get('data_type_label', p.get('data_type', '—'))} "
                f"| `{p.get('tool_name', '—')}` "
                f"| {p.get('time_scope', '—')} "
                f"| {p.get('unit', '—')} "
                f"| {p.get('model_version', '—')} "
                f"| {p.get('data_source', '—')} "
                f"| {p.get('caveat', '—')} |"
            )
        lines.append('')
    lines.extend([
        '## 三、核心分析结论与依据',
        '',
        reply.strip(),
        '',
        '## 四、工具执行轨迹',
        '',
    ])
    for step in completed:
        lines.append(f"- **{step.get('label')}** (`{step.get('tool')}`, {step.get('duration_ms', 0)} ms): {step.get('summary', '')}")
    return '\n'.join(lines)


def _offline_tool_calls(
    message: str,
    semantics: dict[str, object],
    registry: ToolRegistry,
    table_id: str | None = None,
) -> tuple[list[ToolCall], str | None]:
    """无可用在线 LLM 时的确定性规划器（优先使用推荐流水线并兼容基础单工具序列）。"""
    text = str(message or '').strip()
    lowered = text.lower()
    if semantics.get('hard_clarification'):
        return [], str(semantics['hard_clarification'])
    if semantics.get('clarification'):
        return [], str(semantics['clarification'])

    if not semantics.get('domain_hit'):
        if any(k in lowered for k in ('论文', '文献', 'doi')):
            return [ToolCall(tool='search_energy_literature', args={'query': text[:200], 'max_results': 5})], None
        return [], None

    # 若携带上传表格且注册表有表格分析工具，优先分析表格
    if table_id and registry.get_definition('analyze_uploaded_table'):
        return [ToolCall(tool='analyze_uploaded_table', args={'table_id': table_id, 'question': text[:200]})], None

    scenarios = semantics.get('scenarios') or {}
    deltas = list(scenarios.get('deltas') or [])
    include_shutdown = bool(scenarios.get('include_shutdown'))
    is_multi_scenario = bool(scenarios.get('is_multi_scenario'))
    windows = list(semantics.get('windows') or [])
    date_class = semantics.get('date_classification')
    target_date = semantics.get('target_date')

    frame = semantics.get('semantic_frame') or {}
    pipeline = list(frame.get('recommended_pipeline') or [])
    is_replay = (frame.get('time') or {}).get('mode') == 'historical_replay'

    # 知识图谱请求
    if any(step.get('tool') == 'query_energy_kg' for step in pipeline) and registry.get_definition('query_energy_kg'):
        return [ToolCall(tool='query_energy_kg', args={'query': text[:150], 'hops': 2})], None

    # 历史指定日期联合分析 或 多情景联合分析 -> 调用增强联合工具
    if (
        registry.get_definition('run_joint_energy_analysis')
        and any(step.get('tool') == 'run_joint_energy_analysis' for step in pipeline)
        and (date_class == 'historical' or is_multi_scenario or len(windows) > 1)
    ):
        joint_step = next(step for step in pipeline if step.get('tool') == 'run_joint_energy_analysis')
        return [ToolCall(tool='run_joint_energy_analysis', args=dict(joint_step.get('args') or {}))], None

    comprehensive = any(k in lowered for k in ('综合', '完整', '决策报告', '报告'))
    project_terms = (
        '我们项目', '本项目', '这个项目', '本系统', '申报书', 'readme', '输入特征', '几维',
        '消融', '物理先验', '混合建模', '发表', 'ieee', '气候', '温度列', '数据剖面',
        '什么叫', '什么是', '区别', '工作原理', '架构',
    )
    wants_project = is_replay or any(k in lowered for k in project_terms)
    wants_literature = any(k in lowered for k in ('论文', '文献', 'doi')) and not wants_project
    wants_forecast = (not is_replay) and (comprehensive or any(k in lowered for k in (
        '高峰', '峰值', '未来', '明天', '后天', '走势', '预测负荷', '负荷预测', '工作日', '周末',
    )))
    wants_twin = (not is_replay) and (comprehensive or (not wants_project and any(k in lowered for k in (
        '孪生', '人群', '设备', '构成', '来源', '谁在用', '工业人口',
    ))))
    wants_metrics = is_replay or comprehensive or any(k in lowered for k in ('可信', '准确', '精度', 'mape', 'mae', '覆盖', '误差'))
    action = semantics.get('temperature_action') or {}
    wants_sim = bool(deltas or include_shutdown or action.get('mode') in ('delta', 'shutdown')) or (
        any(k in lowered for k in ('空调', '节能', '削峰', '阈值', '模拟')) and not wants_project
    )

    calls: list[ToolCall] = []
    if wants_project:
        calls.append(ToolCall(tool='inspect_project_knowledge', args={'topic': text[:200]}))

    if date_class == 'historical' and target_date and registry.get_definition('inspect_historical_load'):
        if wants_forecast or wants_twin:
            calls.append(ToolCall(tool='inspect_historical_load', args={'date': str(target_date)}))
    elif wants_forecast or wants_twin:
        horizon_info = semantics.get('horizon') or parse_forecast_horizon(text)
        if horizon_info.get('error'):
            return [], str(horizon_info['error'])
        hours = int(horizon_info.get('hours') or 24)
        calls.append(ToolCall(tool='forecast_load', args={'horizon_hours': hours}))

    if wants_twin:
        if target_date and date_class == 'historical':
            calls.append(ToolCall(tool='explain_twin', args={'mode': 'date', 'date': str(target_date)}))
        else:
            calls.append(ToolCall(tool='explain_twin', args={'mode': 'next24'}))

    if wants_sim:
        window = str(semantics.get('window') or 'forecast')
        kind = str(semantics.get('kind') or 'cool')
        if (is_multi_scenario or len(windows) > 1) and registry.get_definition('compare_policy_scenarios'):
            calls.append(ToolCall(
                tool='compare_policy_scenarios',
                args={
                    'deltas': deltas,
                    'include_shutdown': include_shutdown,
                    'window': window,
                    'windows': windows if len(windows) > 1 else None,
                    'kind': kind,
                },
            ))
        elif action.get('mode') == 'shutdown':
            calls.append(ToolCall(tool='simulate_policy', args={'shutdown': True, 'window': window, 'kind': kind}))
        elif action.get('mode') == 'delta':
            calls.append(ToolCall(tool='simulate_policy', args={'delta': float(action['delta']), 'window': window, 'kind': kind}))
        elif deltas:
            calls.append(ToolCall(tool='simulate_policy', args={'delta': float(deltas[0]), 'window': window, 'kind': kind}))
        else:
            return [], '请明确空调阈值的调整方向和幅度（-3 至 +4°C）或“关闭全部空调”，再执行模拟。'

    if wants_metrics:
        calls.append(ToolCall(tool='inspect_metrics', args={}))
    if wants_literature:
        calls.append(ToolCall(tool='search_energy_literature', args={'query': text[:200], 'max_results': 5}))
    if not calls:
        calls.append(ToolCall(tool='inspect_project_knowledge', args={'topic': text[:200]}))
    return calls, None


class UrbanPulseAgentRuntime:
    """结合通用 Agent Loop、工具注册表与六要素语义中间层。"""

    def __init__(self, rt: Runtime, include_enhanced_tools: bool = True):
        self.rt = rt
        self.include_enhanced_tools = include_enhanced_tools
        self.tool_registry: ToolRegistry = build_urban_pulse_tool_registry(rt, include_enhanced=include_enhanced_tools)
        self.context_builder = ContextBuilder()

    def _call_llm(self, client: object, messages: list[dict[str, str]]) -> str:
        if hasattr(client, 'chat'):
            return str(client.chat(messages))  # type: ignore[attr-defined]
        resp = client.complete(messages)  # type: ignore[attr-defined]
        if isinstance(resp, dict):
            return str(resp.get('content') or '')
        return str(resp)

    def _build_response(
        self,
        *,
        session_id: str,
        planner_mode: str,
        model: str,
        configured: bool,
        reply: str,
        plan: list[dict[str, object]],
        sources: list[dict[str, object]],
        guardrail: str,
        needs_input: bool = False,
        fallback_reason: str | None = None,
        semantic_frame: dict[str, object] | None = None,
        provenances: list[dict[str, str]] | None = None,
        charts: list[dict[str, object]] | None = None,
        report_markdown: str | None = None,
    ) -> dict[str, object]:
        succeeded = [step for step in plan if step['status'] == 'completed']
        status = (
            'needs_input'
            if needs_input
            else ('completed' if len(succeeded) == len(plan) else 'partial')
        )
        return {
            'session_id': session_id,
            'mode': 'energy-agent',
            'agent_engine': 'agent-core',
            'planner_mode': planner_mode,
            'model': model,
            'model_configured': configured,
            'tavily_configured': bool(TAVILY_API_KEY),
            'reply': reply,
            'plan': plan,
            'tools_used': len(succeeded),
            'status': status,
            'needs_input': needs_input,
            'sources': sources[:6],
            'web_research_enabled': ENERGY_WEB_ENABLED,
            'guardrail': guardrail,
            'fallback_reason': fallback_reason,
            'semantic_frame': semantic_frame,
            'provenances': provenances or [],
            'charts': (charts or [])[:4],
            'report_markdown': report_markdown,
        }

    def _guardrail_text(self, planner_mode: str, plan: list[dict[str, object]]) -> str:
        if planner_mode == 'policy-guard':
            return '请求已由精准安全边界前置拦截。'
        if not plan:
            return '通用对话内核直接回答；涉及项目数据或最新资料时自动调用受控工具。'
        search_hint = 'Tavily 全网公开只读检索' if TAVILY_API_KEY else '公开只读检索'
        return f'语义中间层 + 多轮工具调用 · 业务数字来自确定性工具，外部信息来自 {search_hint}与 Crossref。'

    def stream_turn(
        self,
        message: str,
        session_id: str | None = None,
        history: list[dict] | None = None,
        client: object | None = None,
        table_id: str | None = None,
        enable_semantic_layer: bool = True,
    ) -> Iterator[dict[str, object]]:
        """执行一轮对话并流式输出 semantic / tool_start / tool_done / delta / done 事件。"""
        sid = session_id or f'energy-{uuid.uuid4().hex[:10]}'
        llm = client or LLMClient()
        model_name = getattr(llm, 'model', getattr(llm, 'model_name', LLM_MODEL))
        configured = bool(getattr(llm, 'configured', True))

        blocked = guard_user_request(message)
        if blocked:
            res = self._build_response(
                session_id=sid,
                planner_mode='policy-guard',
                model=model_name,
                configured=configured,
                reply=blocked['reply'],
                plan=[],
                sources=[],
                guardrail=f"请求已由精准安全策略拦截：{blocked['kind']}。",
            )
            yield {'type': 'delta', 'content': blocked['reply']}
            yield {'type': 'done', 'result': res}
            return

        if enable_semantic_layer:
            semantics = analyze_domain_semantics(message, self.rt, table_id=table_id)
            semantic_contexts = build_semantic_contexts(message, self.rt, table_id=table_id)
            semantic_frame = semantics.get('semantic_frame') if semantics.get('domain_hit') else None
        else:
            semantics = {
                'domain_hit': False, 'hints': [], 'clarification': None, 'hard_clarification': None,
                'semantic_frame': None, 'scenarios': {}, 'windows': [],
            }
            semantic_contexts = []
            semantic_frame = None

        if isinstance(semantic_frame, dict):
            yield {'type': 'semantic', 'semantic_frame': semantic_frame}

        # 语义校验规则门控：缺关键参数 / 越界 / 不支持任务直接追问或说明，不猜测也不调用工具
        if enable_semantic_layer and semantics.get('domain_hit') and semantics.get('hard_clarification'):
            clar_text = str(semantics['hard_clarification'])
            res = self._build_response(
                session_id=sid,
                planner_mode='semantic-gate',
                model=model_name,
                configured=configured,
                reply=clar_text,
                plan=[],
                sources=[],
                guardrail='语义中间层校验拦截：参数缺失或超出支持范围，直接向用户澄清，不臆测默认值。',
                needs_input=True,
                semantic_frame=semantic_frame if isinstance(semantic_frame, dict) else None,
            )
            yield {'type': 'delta', 'content': clar_text}
            yield {'type': 'done', 'result': res}
            return

        user_content = str(message).strip()[:4000]
        if table_id and enable_semantic_layer:
            user_content += f'\n\n[系统提示：当前对话已挂载用户上传负荷表格 table_id={table_id}，请优先调用 analyze_uploaded_table 进行计算]'

        working_history = [*_sanitize_history(history), {'role': 'user', 'content': user_content}]
        tools = self.tool_registry.list_definitions()
        shared: dict[str, object] = {'sources': [], 'provenances': [], 'charts': []}
        plan: list[dict[str, object]] = []

        if not configured:
            offline_calls, clarification = _offline_tool_calls(message, semantics, self.tool_registry, table_id=table_id)
            if clarification:
                res = self._build_response(
                    session_id=sid,
                    planner_mode='offline-fallback',
                    model=model_name,
                    configured=False,
                    reply=clarification,
                    plan=[],
                    sources=[],
                    guardrail='参数不明确或超出物理范围时先向用户追问澄清，不猜测默认值。',
                    needs_input=True,
                    fallback_reason='LLM_API_KEY 未配置',
                    semantic_frame=semantic_frame if isinstance(semantic_frame, dict) else None,
                )
                yield {'type': 'delta', 'content': clarification}
                yield {'type': 'done', 'result': res}
                return

            outputs: list[str] = []
            boundaries: list[str] = []
            for call in offline_calls:
                defn = self.tool_registry.get_definition(call.tool)
                yield {
                    'type': 'tool_start',
                    'step': {'id': len(plan) + 1, 'key': call.tool, 'label': defn.label if defn else call.tool, 'tool': defn.endpoint if defn else call.tool, 'status': 'running'},
                }
                tr = self.tool_registry.execute(call.tool, call.args, shared)
                _collect_tool_artifacts(tr, shared)
                step = _plan_step_from_result(len(plan) + 1, tr, self.tool_registry)
                plan.append(step)
                yield {'type': 'tool_done', 'step': step}
                if tr.ok and step['summary']:
                    outputs.append(str(step['summary']))
                if tr.ok and step['boundary'] and step['boundary'] not in boundaries:
                    boundaries.append(str(step['boundary']))
                elif not tr.ok and tr.error:
                    outputs.append(f'工具执行异常：{tr.error}')
            if not outputs:
                reply_text = '当前未配置在线 LLM API Key（处于离线模式），仅支持城市脉搏负荷预测、数字孪生分解、空调策略与指标查询。请配置 API Key 后开启完整通用问答。'
            else:
                reply_text = '\n\n'.join(outputs)
                if boundaries:
                    reply_text += '\n\n> 口径边界：' + '；'.join(boundaries)
            provs = deduplicate_provenances(list(shared.get('provenances', [])))  # type: ignore[arg-type]
            charts = list(shared.get('charts', []))  # type: ignore[arg-type]
            report_md = _build_analysis_report(
                message=message,
                reply=reply_text,
                semantic_frame=semantic_frame if isinstance(semantic_frame, dict) else None,
                provenances=provs,
                plan=plan,
            )
            res = self._build_response(
                session_id=sid,
                planner_mode='offline-fallback',
                model=model_name,
                configured=False,
                reply=reply_text,
                plan=plan,
                sources=list(shared.get('sources', [])),  # type: ignore[arg-type]
                guardrail=self._guardrail_text('offline-fallback', plan),
                fallback_reason='LLM_API_KEY 未配置',
                semantic_frame=semantic_frame if isinstance(semantic_frame, dict) else None,
                provenances=provs,
                charts=charts,
                report_markdown=report_md,
            )
            yield {'type': 'delta', 'content': reply_text}
            yield {'type': 'done', 'result': res}
            return

        # 多轮 Agent Loop（支持流式输出 + 自动协议修复）
        seen_calls: set[str] = set()
        for _round in range(MAX_TOOL_ROUNDS):
            request_messages = self.context_builder.build_messages(
                history=working_history,
                available_tools=tools,
                external_system_contexts=semantic_contexts,
            )
            streamed_any = False
            try:
                if hasattr(llm, 'chat_stream'):
                    delta_q: queue.Queue[tuple[str, object]] = queue.Queue()

                    def _worker() -> None:
                        try:
                            full = llm.chat_stream(request_messages, lambda chunk: delta_q.put(('delta', chunk)))
                            delta_q.put(('finish', full))
                        except Exception as exc:
                            delta_q.put(('error', exc))

                    threading.Thread(target=_worker, daemon=True).start()
                    assistant_raw = ''
                    while True:
                        kind, data = delta_q.get()
                        if kind == 'delta':
                            streamed_any = True
                            yield {'type': 'delta', 'content': str(data)}
                        elif kind == 'error':
                            raise data  # type: ignore[misc]
                        else:
                            assistant_raw = str(data)
                            break
                else:
                    assistant_raw = self._call_llm(llm, request_messages)
            except LLMClientError as exc:
                offline_calls, clarification = _offline_tool_calls(message, semantics, self.tool_registry, table_id=table_id)
                if clarification and not plan:
                    res = self._build_response(
                        session_id=sid,
                        planner_mode='offline-fallback',
                        model=model_name,
                        configured=configured,
                        reply=clarification,
                        plan=[],
                        sources=[],
                        guardrail='LLM 暂不可用，触发参数澄清兜底。',
                        needs_input=True,
                        fallback_reason=str(exc),
                        semantic_frame=semantic_frame if isinstance(semantic_frame, dict) else None,
                    )
                    yield {'type': 'delta', 'content': clarification}
                    yield {'type': 'done', 'result': res}
                    return
                if not plan and offline_calls:
                    outputs = []
                    for call in offline_calls:
                        tr = self.tool_registry.execute(call.tool, call.args, shared)
                        _collect_tool_artifacts(tr, shared)
                        step = _plan_step_from_result(len(plan) + 1, tr, self.tool_registry)
                        plan.append(step)
                        yield {'type': 'tool_done', 'step': step}
                        if tr.ok and step['summary']:
                            outputs.append(str(step['summary']))
                    fallback_text = '\n\n'.join(outputs) or f'在线模型暂时不可用（{exc}）。'
                else:
                    fallback_text = f'在线模型连接异常（{exc}），请稍后重试或检查网络与 API 配置。'
                provs = deduplicate_provenances(list(shared.get('provenances', [])))  # type: ignore[arg-type]
                charts = list(shared.get('charts', []))  # type: ignore[arg-type]
                report_md = _build_analysis_report(
                    message=message,
                    reply=fallback_text,
                    semantic_frame=semantic_frame if isinstance(semantic_frame, dict) else None,
                    provenances=provs,
                    plan=plan,
                )
                res = self._build_response(
                    session_id=sid,
                    planner_mode='offline-fallback',
                    model=model_name,
                    configured=configured,
                    reply=fallback_text,
                    plan=plan,
                    sources=list(shared.get('sources', [])),  # type: ignore[arg-type]
                    guardrail=self._guardrail_text('offline-fallback', plan),
                    fallback_reason=str(exc),
                    semantic_frame=semantic_frame if isinstance(semantic_frame, dict) else None,
                    provenances=provs,
                    charts=charts,
                    report_markdown=report_md,
                )
                yield {'type': 'delta', 'content': fallback_text}
                yield {'type': 'done', 'result': res}
                return

            try:
                payload = parse_model_output(assistant_raw)
            except ProtocolError as exc:
                working_history.append({'role': 'assistant', 'content': assistant_raw})
                working_history.append({
                    'role': 'user',
                    'content': build_tool_results_message([{
                        'tool': 'protocol_validation',
                        'args': {},
                        'ok': False,
                        'output': '',
                        'error': f'工具协议解析失败: {exc}。请只输出合法 JSON 对象或纯文本最终回答。',
                    }]),
                })
                continue

            if isinstance(payload, FinalPayload):
                if not streamed_any:
                    yield {'type': 'delta', 'content': payload.content}
                provs = deduplicate_provenances(list(shared.get('provenances', [])))  # type: ignore[arg-type]
                charts = list(shared.get('charts', []))  # type: ignore[arg-type]
                report_md = _build_analysis_report(
                    message=message,
                    reply=payload.content,
                    semantic_frame=semantic_frame if isinstance(semantic_frame, dict) else None,
                    provenances=provs,
                    plan=plan,
                )
                res = self._build_response(
                    session_id=sid,
                    planner_mode='agent-core',
                    model=model_name,
                    configured=configured,
                    reply=payload.content,
                    plan=plan,
                    sources=list(shared.get('sources', [])),  # type: ignore[arg-type]
                    guardrail=self._guardrail_text('agent-core', plan),
                    semantic_frame=semantic_frame if isinstance(semantic_frame, dict) else None,
                    provenances=provs,
                    charts=charts,
                    report_markdown=report_md,
                )
                yield {'type': 'done', 'result': res}
                return

            assert isinstance(payload, ToolCallsPayload)
            working_history.append({'role': 'assistant', 'content': assistant_raw})
            batch_protocol_results: list[dict[str, object]] = []
            for call in payload.calls:
                sig = json.dumps([call.tool, call.args], ensure_ascii=False, sort_keys=True)
                defn = self.tool_registry.get_definition(call.tool)
                running_step = {
                    'id': len(plan) + 1,
                    'key': call.tool,
                    'label': defn.label if defn else call.tool,
                    'tool': defn.endpoint if defn else call.tool.upper(),
                    'status': 'running',
                }
                yield {'type': 'tool_start', 'step': running_step}
                if sig in seen_calls:
                    tr = ToolExecutionResult(
                        tool=call.tool, args=call.args, ok=False, error='重复调用相同工具与参数，请直接使用前序返回结果。',
                    )
                else:
                    seen_calls.add(sig)
                    tr = self.tool_registry.execute(call.tool, call.args, shared)
                _collect_tool_artifacts(tr, shared)
                step = _plan_step_from_result(len(plan) + 1, tr, self.tool_registry)
                plan.append(step)
                yield {'type': 'tool_done', 'step': step}
                batch_protocol_results.append(tr.to_protocol_dict())
            working_history.append({
                'role': 'user',
                'content': build_tool_results_message(batch_protocol_results),
            })

        summary_text = '\n\n'.join(str(s['summary']) for s in plan if s['status'] == 'completed' and s['summary']) or '已完成工具执行，请查看下方工具记录。'
        provs = deduplicate_provenances(list(shared.get('provenances', [])))  # type: ignore[arg-type]
        charts = list(shared.get('charts', []))  # type: ignore[arg-type]
        report_md = _build_analysis_report(
            message=message,
            reply=summary_text,
            semantic_frame=semantic_frame if isinstance(semantic_frame, dict) else None,
            provenances=provs,
            plan=plan,
        )
        yield {'type': 'delta', 'content': summary_text}
        res = self._build_response(
            session_id=sid,
            planner_mode='agent-core',
            model=model_name,
            configured=configured,
            reply=summary_text,
            plan=plan,
            sources=list(shared.get('sources', [])),  # type: ignore[arg-type]
            guardrail=self._guardrail_text('agent-core', plan),
            semantic_frame=semantic_frame if isinstance(semantic_frame, dict) else None,
            provenances=provs,
            charts=charts,
            report_markdown=report_md,
        )
        yield {'type': 'done', 'result': res}

    def run_turn(
        self,
        message: str,
        session_id: str | None = None,
        history: list[dict] | None = None,
        client: object | None = None,
        table_id: str | None = None,
        enable_semantic_layer: bool = True,
    ) -> dict[str, object]:
        final_result: dict[str, object] | None = None
        for event in self.stream_turn(
            message,
            session_id=session_id,
            history=history,
            client=client,
            table_id=table_id,
            enable_semantic_layer=enable_semantic_layer,
        ):
            if event.get('type') == 'done':
                final_result = event['result']  # type: ignore[assignment]
        assert final_result is not None
        return final_result


_RUNTIME_LOCK = threading.Lock()
_AGENT_RUNTIME: UrbanPulseAgentRuntime | None = None


def get_agent_runtime(rt: Runtime) -> UrbanPulseAgentRuntime:
    global _AGENT_RUNTIME
    with _RUNTIME_LOCK:
        if _AGENT_RUNTIME is None or _AGENT_RUNTIME.rt is not rt:
            _AGENT_RUNTIME = UrbanPulseAgentRuntime(rt)
        return _AGENT_RUNTIME
