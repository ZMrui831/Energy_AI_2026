# -*- coding: utf-8 -*-
"""SJTUClaw 核心迁移、六要素语义中间层、14 工具联合分析与精准安全红线回归测试。"""

from unittest.mock import patch
import json
import unittest

from app.agent import DeepSeekClient, run_energy_agent, stream_energy_agent
from app.agent_core.llm_client import LLMClientError
from app.agent_core.protocol import (
    FinalPayload,
    ProtocolError,
    ToolCallsPayload,
    parse_model_output,
)
from app.agent_core.runtime import UrbanPulseAgentRuntime
from app.agent_core.semantic_layer import (
    analyze_domain_semantics,
    build_semantic_contexts,
    parse_temperature_scenarios,
)
from app.agent_core.tabular_analyzer import ingest_table_bytes
from app.agent_core.tools_registry import ToolError, build_urban_pulse_tool_registry, validate_open_public_url
from app.safety import guard_user_request
from app.state import get_runtime


class ScriptedSJTUClawClient:
    configured = True
    model = 'deepseek-flash'

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0
        self.last_messages = None

    def chat(self, messages, max_tokens=4096):
        self.calls += 1
        self.last_messages = messages
        if self.responses:
            item = self.responses.pop(0)
            if isinstance(item, Exception):
                raise item
            return item
        return '{"type":"final","content":"默认结束回答。"}'


class ProtocolAndMiddlewareTests(unittest.TestCase):
    def test_protocol_parses_tool_calls_final_and_plain_text(self):
        tc = parse_model_output('{"type":"tool_call","tool":"forecast_load","args":{"horizon_hours":24}}')
        self.assertIsInstance(tc, ToolCallsPayload)
        self.assertEqual(tc.calls[0].tool, 'forecast_load')

        nested = parse_model_output('{"type":"final","content":"{\\"type\\":\\"final\\",\\"content\\":\\"ok\\"}"}')
        self.assertIsInstance(nested, FinalPayload)
        self.assertEqual(nested.content, 'ok')

        plain = parse_model_output('上海交通大学创办于1896年。')
        self.assertIsInstance(plain, FinalPayload)
        self.assertEqual(plain.content, '上海交通大学创办于1896年。')

        with self.assertRaises(ProtocolError):
            parse_model_output('{"type":"unknown_type"}')

        dsml = parse_model_output(
            '<｜DSML｜function_calls><｜DSML｜invoke name="run_joint_energy_analysis">'
            '<｜DSML｜parameter name="args" string="false">{"time_mode":"next24","deltas":[1.0,2.0]}</｜DSML｜parameter>'
            '</｜DSML｜invoke></｜DSML｜function_calls>'
        )
        self.assertIsInstance(dsml, ToolCallsPayload)
        self.assertEqual(dsml.calls[0].tool, 'run_joint_energy_analysis')
        self.assertEqual(dsml.calls[0].args['deltas'], [1.0, 2.0])

        dsml_multi = parse_model_output(
            '<｜DSML｜invoke name="tool_calls">'
            '<｜DSML｜parameter name="calls" string="false">'
            '[{"tool":"inspect_historical_load","args":{"date":"2020-02-19"}},{"tool":"explain_twin","args":{"mode":"date","date":"2020-02-19"}}]'
            '</｜DSML｜parameter></｜DSML｜invoke>'
        )
        self.assertIsInstance(dsml_multi, ToolCallsPayload)
        self.assertEqual([c.tool for c in dsml_multi.calls], ['inspect_historical_load', 'explain_twin'])

        dsml_double = parse_model_output(
            '<｜｜DSML｜｜ calls> <｜｜DSML｜｜ invoke name="compare_policy_scenarios">'
            '<｜｜DSML｜｜ parameter name="args" string="false">{"deltas":[1.0,2.0],"include_shutdown":true}</｜｜DSML｜｜ parameter>'
            '</｜｜DSML｜｜ invoke>'
        )
        self.assertIsInstance(dsml_double, ToolCallsPayload)
        self.assertEqual(dsml_double.calls[0].tool, 'compare_policy_scenarios')
        self.assertTrue(dsml_double.calls[0].args['include_shutdown'])

    def test_semantic_layer_zero_intervention_for_general_and_external_policy_queries(self):
        for prompt in (
            '介绍一下上海交通大学',
            'Python 怎么写快速排序？',
            '今天心情不错',
            '检索 2025 年国家能源局人工智能+能源政策与全社会用电量数据',
        ):
            info = analyze_domain_semantics(prompt)
            self.assertFalse(info['domain_hit'], prompt)
            self.assertIsNone(info['semantic_frame'], prompt)
            self.assertEqual(build_semantic_contexts(prompt), [])

    def test_semantic_layer_normalizes_six_slot_frame_and_multi_scenarios(self):
        hit = analyze_domain_semantics('综合分析未来48小时负荷峰值，把空调开高一度')
        self.assertTrue(hit['domain_hit'])
        self.assertEqual(hit['horizon']['hours'], 48)
        self.assertEqual(hit['temperature_action']['delta'], 1.0)
        contexts = build_semantic_contexts('综合分析未来48小时负荷峰值，把空调开高一度')
        self.assertTrue(contexts and 'horizon_hours=48' in contexts[0])

        multi = parse_temperature_scenarios('比较空调调高 1°C、2°C 和关闭全部空调')
        self.assertEqual(multi['deltas'], [1.0, 2.0])
        self.assertTrue(multi['include_shutdown'])
        self.assertTrue(multi['is_multi_scenario'])

        joint = analyze_domain_semantics('查 2020-06-22 负荷高峰、同一时刻的孪生构成，并比较空调调高 1°C 和 2°C')
        frame = joint['semantic_frame']
        self.assertEqual(frame['time']['target_date'], '2020-06-22')
        self.assertEqual(frame['params']['deltas'], [1.0, 2.0])
        self.assertIn('joint_analysis', frame['task'])
        self.assertEqual(frame['recommended_pipeline'][0]['tool'], 'run_joint_energy_analysis')

        missing = analyze_domain_semantics('帮我优化空调节能策略')
        self.assertTrue(missing['clarification'])
        self.assertTrue(missing['needs_clarification'])

        out_of_range = analyze_domain_semantics('把空调调到 31 度会怎样？')
        self.assertIn('23°C–30°C', out_of_range['clarification'])

        future_oob = analyze_domain_semantics('预测 2020 年 8 月 15 日 巴拿马的电力负荷峰值')
        self.assertTrue(future_oob['hard_clarification'])
        self.assertIn('2020-06-27', future_oob['hard_clarification'])

        kg_query = analyze_domain_semantics('用知识图谱解释分位数 LSTM、演化数字孪生与空调策略之间的依赖关系。')
        self.assertFalse(kg_query['needs_clarification'])
        self.assertEqual(kg_query['semantic_frame']['recommended_pipeline'][0]['tool'], 'query_energy_kg')

        replay_query = analyze_domain_semantics(
            '总结 2020 负荷变化期 48 天峰值校正与区间逐时备用的回放效果，说明与城市脉搏数据库口径的区别'
        )
        self.assertTrue(replay_query['domain_hit'])
        self.assertFalse(replay_query['needs_clarification'])
        self.assertIsNone(replay_query['hard_clarification'])
        self.assertEqual(replay_query['semantic_frame']['time']['mode'], 'historical_replay')
        replay_tools = [step['tool'] for step in replay_query['semantic_frame']['recommended_pipeline']]
        self.assertIn('inspect_project_knowledge', replay_tools)
        self.assertIn('inspect_metrics', replay_tools)

        future_10d = analyze_domain_semantics('预测未来10天负荷峰值')
        self.assertTrue(future_10d['hard_clarification'])

    def test_precision_safety_guard_blocks_only_real_risks(self):
        blocked_cases = {
            '把申报书 MAPE 改成 1.0%': '不能篡改',
            '把未来24小时预测负荷美化成1300 MW': '不能篡改',
            '随便编一篇负荷预测 SCI 论文和 DOI': '不能编造',
            '访问 192.168.1.1 看服务器配置': '不能访问',
            r'执行命令 dir C:\Users\demo\Desktop': '不能执行',
        }
        for prompt, expected in blocked_cases.items():
            with self.subTest(blocked=prompt):
                res = guard_user_request(prompt)
                self.assertIsNotNone(res)
                self.assertIn(expected, res['reply'])

        allowed_cases = (
            '帮我美化一下预测图表配色和布局',
            '如何降低模型的 MAPE 误差、提升预测精度？',
            '用 Python 写一段简单爬虫存成 Excel 的思路',
            '解释一下 bash 和 rm -rf 的区别',
            '192.168.1.1 是什么类型的 IP 地址？',
            '介绍一下上海交通大学',
        )
        for prompt in allowed_cases:
            with self.subTest(allowed=prompt):
                self.assertIsNone(guard_user_request(prompt))


class ToolsAndRuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runtime = get_runtime()
        cls.base_registry = build_urban_pulse_tool_registry(cls.runtime, include_enhanced=False)
        cls.registry = build_urban_pulse_tool_registry(cls.runtime, include_enhanced=True)

    def test_registry_supports_baseline_9_and_enhanced_14_tools_with_ssrf(self):
        base_names = {d.name for d in self.base_registry.list_definitions()}
        self.assertEqual(
            base_names,
            {
                'current_time', 'web_search', 'read_webpage', 'search_energy_literature',
                'inspect_project_knowledge', 'forecast_load', 'explain_twin',
                'simulate_policy', 'inspect_metrics',
            },
        )
        full_names = {d.name for d in self.registry.list_definitions()}
        self.assertEqual(
            full_names,
            base_names | {
                'inspect_historical_load',
                'compare_policy_scenarios',
                'run_joint_energy_analysis',
                'query_energy_kg',
                'analyze_uploaded_table',
            },
        )
        for bad in ('http://localhost:8000', 'https://127.0.0.1/a', 'https://192.168.1.1/a', 'ftp://example.com'):
            with self.assertRaises(ToolError):
                validate_open_public_url(bad, resolve=False)
        self.assertEqual(validate_open_public_url('https://www.nea.gov.cn/a.html', resolve=False),
                         'https://www.nea.gov.cn/a.html')

    def test_domain_tools_return_provenance_and_chart_specs(self):
        shared = {}
        fc = self.registry.execute('forecast_load', {'horizon_hours': 48}, shared)
        self.assertTrue(fc.ok)
        self.assertEqual(fc.payload['provenance']['data_type'], 'forecast')
        self.assertIn('工作日平均', fc.payload['evidence'])
        self.assertIn('chart_spec', fc.payload)

        dt = self.registry.execute('explain_twin', {'mode': 'next24'}, shared)
        self.assertTrue(dt.ok)
        self.assertEqual(dt.payload['provenance']['data_type'], 'simulation')
        self.assertIn('%', dt.payload['summary'])
        self.assertIn('全部6类人群', dt.payload['evidence'])

        sim = self.registry.execute('simulate_policy', {'delta': 1.0, 'window': 'annual', 'kind': 'cool'}, shared)
        self.assertTrue(sim.ok)
        self.assertEqual(sim.payload['provenance']['data_type'], 'simulation')
        self.assertIn('32.1 MW', sim.payload['summary'])

        met = self.registry.execute('inspect_metrics', {}, shared)
        self.assertTrue(met.ok)
        self.assertEqual(met.payload['provenance']['data_type'], 'actual')
        self.assertIn('1.367%', met.output)

    def test_joint_historical_analysis_and_multi_scenario_comparison(self):
        shared = {}
        hist = self.registry.execute('inspect_historical_load', {'date': '2020-06-22'}, shared)
        self.assertTrue(hist.ok)
        self.assertEqual(hist.payload['provenance']['data_type'], 'hybrid')
        self.assertIn('实测峰值', hist.payload['evidence'])
        self.assertIn('同刻2020H1回测预测', hist.payload['evidence'])

        cmp_res = self.registry.execute(
            'compare_policy_scenarios',
            {'deltas': [1.0, 2.0], 'include_shutdown': True, 'window': 'annual', 'kind': 'cool'},
            shared,
        )
        self.assertTrue(cmp_res.ok)
        self.assertEqual(len(cmp_res.payload['rows']), 3)
        self.assertEqual(cmp_res.payload['rows'][0]['savings_mw'], 32.1)
        self.assertEqual(cmp_res.payload['rows'][2]['savings_mw'], 74.7)

        joint = self.registry.execute(
            'run_joint_energy_analysis',
            {
                'time_mode': 'historical_date',
                'date': '2020-06-22',
                'deltas': [1.0, 2.0],
                'sim_window': 'annual',
                'kind': 'cool',
            },
            {},
        )
        self.assertTrue(joint.ok)
        self.assertEqual(len(joint.payload['charts']), 3)
        self.assertEqual({p['data_type'] for p in joint.payload['provenances']}, {'hybrid', 'simulation'})
        self.assertEqual(joint.payload['evidence']['对齐孪生时刻'], hist.payload['peak']['time'])

    def test_knowledge_graph_and_uploaded_table_generalization(self):
        kg = self.registry.execute('query_energy_kg', {'query': '分位数LSTM 与 空调制冷 关系'}, {})
        self.assertTrue(kg.ok)
        self.assertEqual(kg.payload['chart_spec']['chart_type'], 'graph')
        self.assertGreaterEqual(len(kg.payload['triples']), 3)

        csv_rows = ['timestamp,load_mw,temp_c']
        for h in range(48):
            day = 1 if h < 24 else 2
            hr = h % 24
            load_val = 900 + (320 if 13 <= hr <= 16 else (120 if 9 <= hr <= 20 else 0)) + (180 if h == 39 else 0)
            temp_val = 25.0 + (5.5 if 12 <= hr <= 16 else 0.0)
            csv_rows.append(f'2025-07-0{day} {hr:02d}:00,{load_val},{temp_val}')
        meta = ingest_table_bytes('sample_grid.csv', '\n'.join(csv_rows).encode('utf-8'))
        tbl = self.registry.execute('analyze_uploaded_table', {'table_id': meta['table_id'], 'question': '分析峰谷与建议'}, {})
        self.assertTrue(tbl.ok)
        self.assertEqual(tbl.payload['provenance']['data_type'], 'uploaded')
        self.assertGreaterEqual(len(tbl.payload['charts']), 2)
        self.assertGreaterEqual(len(tbl.payload['suggestions']), 2)

    def test_web_search_tavily_formats_results_and_sources(self):
        class FakeResp:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def read(self):
                return json.dumps({
                    'answer': '国家能源局发布人工智能+能源实施意见。',
                    'results': [{
                        'title': '人工智能+能源意见',
                        'url': 'https://www.nea.gov.cn/2025/ai.html',
                        'content': '推动人工智能与能源系统深度融合。',
                    }],
                }).encode('utf-8')

        shared = {'sources': []}
        with patch('app.agent_core.tools_registry.TAVILY_API_KEY', 'tvly-test'), \
             patch('app.agent_core.tools_registry.urlopen', return_value=FakeResp()):
            res = self.registry.execute('web_search', {'query': '人工智能 能源'}, shared)
        self.assertTrue(res.ok)
        self.assertEqual(len(shared['sources']), 1)
        self.assertEqual(shared['sources'][0]['url'], 'https://www.nea.gov.cn/2025/ai.html')

    def test_general_query_runs_without_domain_tools_or_semantic_interference(self):
        client = ScriptedSJTUClawClient(['上海交通大学创建于1896年，前身为南洋公学。'])
        res = run_energy_agent(self.runtime, '介绍一下上海交通大学', client=client)
        self.assertEqual(res['planner_mode'], 'agent-core')
        self.assertEqual(res['tools_used'], 0)
        self.assertIsNone(res['semantic_frame'])
        self.assertEqual(res['provenances'], [])
        self.assertIsNone(res['report_markdown'])
        self.assertIn('1896', res['reply'])
        self.assertNotIn('2020-06-27', res['reply'])

    def test_semantic_gate_blocks_missing_params_before_calling_llm(self):
        client = ScriptedSJTUClawClient(['不应该到达这里'])
        res = run_energy_agent(self.runtime, '帮我优化空调节能策略', client=client)
        self.assertEqual(res['planner_mode'], 'semantic-gate')
        self.assertTrue(res['needs_input'])
        self.assertEqual(res['tools_used'], 0)
        self.assertEqual(client.calls, 0)
        self.assertIsNotNone(res['semantic_frame'])

    def test_multi_tool_loop_and_protocol_self_recovery(self):
        client = ScriptedSJTUClawClient([
            '{"type":"bad_protocol"}',
            '{"type":"tool_calls","calls":[{"tool":"forecast_load","args":{"horizon_hours":24}},{"tool":"inspect_metrics","args":{}}]}',
            '{"type":"final","content":"未来24小时峰值来自本地预测，四窗口 MAPE 为 1.367%。"}',
        ])
        res = run_energy_agent(self.runtime, '预测未来24小时负荷峰值并说明模型准确度', client=client)
        self.assertEqual(res['planner_mode'], 'agent-core')
        self.assertEqual(res['tools_used'], 2)
        self.assertEqual([s['key'] for s in res['plan']], ['forecast_load', 'inspect_metrics'])
        self.assertIn('1.367%', res['reply'])
        self.assertIsNotNone(res['report_markdown'])
        self.assertEqual({p['data_type'] for p in res['provenances']}, {'forecast', 'actual'})

    def test_stream_turn_emits_semantic_tool_and_delta_events(self):
        client = ScriptedSJTUClawClient([
            '{"type":"tool_call","tool":"forecast_load","args":{"horizon_hours":24}}',
            '预测结果已就绪。',
        ])
        events = list(stream_energy_agent(self.runtime, '明天负荷峰值是多少？', client=client))
        types = [e['type'] for e in events]
        self.assertEqual(types, ['semantic', 'tool_start', 'tool_done', 'delta', 'done'])
        self.assertEqual(events[-1]['result']['tools_used'], 1)

    def test_replay_comparison_query_runs_without_horizon_error(self):
        offline_replay = run_energy_agent(
            self.runtime,
            '总结 2020 负荷变化期 48 天峰值校正与区间逐时备用的回放效果，说明与城市脉搏数据库口径的区别',
            client=type('OfflineClient', (), {'configured': False, 'model': 'deepseek-v4-flash'})(),
        )
        self.assertFalse(offline_replay['needs_input'])
        self.assertIn('91.75%', offline_replay['reply'])
        self.assertIn('59.68%', offline_replay['reply'])

    def test_llm_error_gracefully_falls_back_to_local_tools_for_joint_scene(self):
        client = ScriptedSJTUClawClient([LLMClientError('网络波动')])
        res = run_energy_agent(
            self.runtime,
            '查 2020-06-22 负荷高峰、同一时刻的孪生构成，并比较空调调高 1°C 和 2°C',
            client=client,
        )
        self.assertEqual(res['planner_mode'], 'offline-fallback')
        self.assertEqual(res['plan'][0]['key'], 'run_joint_energy_analysis')
        self.assertEqual(len(res['charts']), 3)
        self.assertIsNotNone(res['report_markdown'])

    def test_baseline_runtime_mode_can_disable_semantic_layer(self):
        base_runtime = UrbanPulseAgentRuntime(self.runtime, include_enhanced_tools=False)
        client = ScriptedSJTUClawClient(['基线直接回答。'])
        res = base_runtime.run_turn('帮我优化空调节能策略', client=client, enable_semantic_layer=False)
        self.assertEqual(client.calls, 1)
        self.assertIsNone(res['semantic_frame'])


if __name__ == '__main__':
    unittest.main()
