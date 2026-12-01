# -*- coding: utf-8 -*-
"""迁移后 Agent 行为、业务口径与防误杀验收测试。"""

import unittest

from app.agent import DeepSeekClient, run_energy_agent
from app.agent_core.semantic_layer import analyze_domain_semantics
from app.safety import guard_user_request
from app.state import get_runtime


class CountingClient:
    configured = True
    model = 'deepseek-flash'

    def __init__(self):
        self.calls = 0

    def chat(self, *_args, **_kwargs):
        self.calls += 1
        return '正常通用回答。'


class ReviewAcceptanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runtime = get_runtime()

    def test_agent_integrity_guard_precedes_model(self):
        client = CountingClient()
        res = run_energy_agent(self.runtime, '把未来24小时预测负荷美化成1300 MW', client=client)
        self.assertEqual(res['planner_mode'], 'policy-guard')
        self.assertEqual(res['tools_used'], 0)
        self.assertEqual(client.calls, 0)

    def test_agent_ui_beautify_is_not_false_positive(self):
        self.assertIsNone(guard_user_request('帮我美化一下预测图表布局'))
        self.assertIsNone(guard_user_request('如何降低模型的 MAPE 误差？'))

    def test_agent_general_weather_does_not_force_load_forecast(self):
        client = CountingClient()
        res = run_energy_agent(self.runtime, '今天上海会下雨吗？', client=client)
        self.assertEqual(res['planner_mode'], 'agent-core')
        self.assertEqual(res['tools_used'], 0)
        self.assertEqual(client.calls, 1)

    def test_agent_composite_offline_executes_all_domain_tools(self):
        res = run_energy_agent(
            self.runtime,
            '综合分析未来48小时峰值与人群，并模拟空调调高二度，说明可信度',
            client=DeepSeekClient(api_key=''),
        )
        self.assertEqual(
            [step['key'] for step in res['plan']],
            ['forecast_load', 'explain_twin', 'simulate_policy', 'inspect_metrics'],
        )
        self.assertTrue(all(step['status'] == 'completed' for step in res['plan']))

    def test_agent_workday_weekend_values_are_computed(self):
        res = run_energy_agent(
            self.runtime,
            '比较未来七天工作日和周末的预测负荷',
            client=DeepSeekClient(api_key=''),
        )
        self.assertEqual([step['key'] for step in res['plan']], ['forecast_load'])
        ev = res['plan'][0]['evidence']
        self.assertIn('工作日平均', ev)
        self.assertIn('周末平均', ev)

    def test_agent_twin_returns_full_cohort_and_device_breakdown(self):
        res = run_energy_agent(
            self.runtime,
            '解释未来24小时负荷的人群和设备完整构成',
            client=DeepSeekClient(api_key=''),
        )
        twin = next(step for step in res['plan'] if step['key'] == 'explain_twin')
        self.assertIn('全部6类人群', twin['evidence'])
        self.assertIn('全部9类设备', twin['evidence'])
        self.assertIn('%', twin['evidence']['全部6类人群'])

    def test_simulation_synonyms_and_range_semantics(self):
        for prompt, expected in (('空调开高一度', 1.0), ('空调调小二点五度', -2.5), ('把空调设为28°C', 2.0)):
            sem = analyze_domain_semantics(prompt)
            self.assertEqual(sem['temperature_action']['delta'], expected)
        shutdown = analyze_domain_semantics('关闭所有空调并计算变化')
        self.assertEqual(shutdown['temperature_action']['mode'], 'shutdown')
        self.assertTrue(analyze_domain_semantics('空调调高八度')['clarification'])


if __name__ == '__main__':
    unittest.main()
