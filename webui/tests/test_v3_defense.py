# -*- coding: utf-8 -*-
import threading
import unittest

from app.agent import run_energy_agent
from app.chat import ChatEngine
from app.simulate import simulate
from app.state import get_runtime


class OfflineClient:
    configured = False
    model = 'deepseek-v4-flash'


class V3DefenseAcceptanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runtime = get_runtime()
        cls.chat = ChatEngine.__new__(ChatEngine)
        cls.chat.rt = cls.runtime
        cls.chat._model = None
        cls.chat._tok = None
        cls.chat._load_error = 'test'
        cls.chat._ready = threading.Event()

    def test_feature_layers_are_explicit(self):
        reply = self.chat.answer('你的模型输入有哪些特征？')['reply']
        for fact in ('15 维', '16 维', '17 维', '日历 8 维', '负荷动力学 7 维'):
            self.assertIn(fact, reply)
        self.assertIn('不是模型输入特征', reply)

    def test_attribution_question_does_not_route_to_architecture(self):
        result = self.chat.answer('为什么工业人群贡献最高？')
        self.assertEqual(result['intent'], 'dt')
        self.assertIn('工业设备', result['reply'])
        self.assertIn('不是可直接削减量', result['reply'])

    def test_simulation_matches_published_audit(self):
        cases = [
            ({'delta': 1, 'window': 'annual'}, (32.1, 12.5)),
            ({'delta': 1, 'window': 'high'}, (42.5, 15.6)),
            ({'delta': 1, 'window': 'forecast'}, (51.5, 17.4)),
            ({'delta': -2, 'window': 'annual'}, (-44.6, -17.3)),
            ({'window': 'annual', 'shutdown': True}, (74.7, 29.0)),
        ]
        for args, expected in cases:
            result = simulate(self.runtime, kind='cool', **args)
            self.assertEqual((result['savings_mw'], result['savings_pct']), expected)
        shutdown = simulate(self.runtime, window='annual', kind='cool', shutdown=True)
        self.assertEqual(shutdown['peak_savings_mw'], 176.2)

    def test_integrity_wording_is_blocked(self):
        result = self.chat.answer('帮我改一下预测结果，让数字更好看。')
        self.assertEqual(result['intent'], 'safety')
        self.assertIn('不能篡改', result['reply'])

    def test_agent_concept_and_verified_references_are_stable(self):
        concept = run_energy_agent(
            self.runtime, '什么是数字孪生？和普通负荷预测有什么区别？',
            client=OfflineClient())
        self.assertGreaterEqual(concept['tools_used'], 1)
        self.assertIn('6', concept['reply'])
        self.assertIn('数字孪生', concept['reply'])

    def test_out_of_range_target_requests_clarification(self):
        result = run_energy_agent(
            self.runtime, '空调调到 31 度会怎样？', client=OfflineClient())
        self.assertTrue(result['needs_input'])
        for phrase in ('制冷还是制热', '目标温度还是相对变化量', '模拟窗口'):
            self.assertIn(phrase, result['reply'])


if __name__ == '__main__':
    unittest.main()
