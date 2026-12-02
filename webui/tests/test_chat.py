# -*- coding: utf-8 -*-
import unittest
import threading

from app.chat import ChatEngine
from app.state import get_runtime


class LocalAssistantAcceptanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runtime = get_runtime()
        cls.engine = ChatEngine.__new__(ChatEngine)
        cls.engine.rt = cls.runtime
        cls.engine._model = None
        cls.engine._tok = None
        cls.engine._load_error = 'test'
        cls.engine._ready = threading.Event()

    def answer(self, prompt):
        return self.engine.answer(prompt)

    def test_01_forecast_uses_interface_and_discloses_boundary(self):
        result = self.answer('明天负荷峰值是多少？')
        self.assertEqual(result['intent'], 'forecast')
        self.assertIn('系统真实预测接口返回', result['reply'])
        self.assertIn('2020-06-27', result['reply'])
        self.assertIn('不是现实世界实时预测', result['reply'])
        self.assertIn('本地规则引擎', result['model_status'])
        self.assertNotIn('ModuleNotFoundError', result['model_status'])
        self.assertNotIn('test', result['model_status'])

    def test_02_out_of_range_forecast_has_no_invented_result(self):
        result = self.answer('预测未来十天的负荷和天气')
        self.assertTrue(result['needs_input'])
        self.assertIn('7 天以内', result['reply'])
        self.assertNotIn('预测峰值为', result['reply'])

    def test_03_accuracy_is_formal_deterministic_scope(self):
        reply = self.answer('预测准确吗，和传统方法比怎么样？')['reply']
        for fact in ('1.470%', '1.367%', '87.27%', '91.75%', '90.97%',
                     '0.5054', '0.685', '1.53%', '点预测表现相当'):
            self.assertIn(fact, reply)
        self.assertIn('概率区间', reply)
        self.assertNotIn('88.9%', reply)
        self.assertNotIn('90.5%', reply)

    def test_04_datasource_and_trust_are_reproducible(self):
        source = self.answer('训练数据从哪里来，截止到哪天？')['reply']
        self.assertIn('Mendeley Data', source)
        self.assertIn('10.17632/byx7sztj59.1', source)
        self.assertIn('巴拿马', source)
        self.assertIn('/api/predict', source)
        trust = self.answer('这个结果可信吗，如何复现核查？')['reply']
        self.assertIn('可复现链路', trust)
        self.assertIn('数据剖面模拟结果，不代表真实城市节能结论', trust)
        self.assertNotIn('无法提供数据来源', trust)

    def test_05_weather_does_not_enter_load_forecast(self):
        result = self.answer('后天会下雨吗，气温多少？')
        self.assertEqual(result['intent'], 'weather')
        self.assertIn('没有接入实时天气 API', result['reply'])
        self.assertNotIn('预测峰值为', result['reply'])

    def test_06_twin_composition_is_complete(self):
        reply = self.answer('数字孪生由哪些人群和设备构成？')['reply']
        for cohort in ('上班族', '学生', '老年人', '居家办公', '商业服务', '工业人口'):
            self.assertIn(cohort, reply)
        for device in ('照明', '空调_制冷', '空调_制热', '冰箱', '烹饪',
                       '热水', '电子设备', '洗衣烘干', '工业设备'):
            self.assertIn(device, reply)

    def test_07_simulation_parses_synonyms_and_rejects_bad_params(self):
        for prompt in ('空调调高一度能省多少', '把空调设为28度', '把空调开低半度'):
            result = self.answer(prompt)
            self.assertEqual(result['intent'], 'simulate')
            self.assertIn('数据剖面模拟结果，不代表真实城市节能结论', result['reply'])
        shutdown = self.answer('关闭全部空调看看变化')['reply']
        self.assertIn('关闭全部空调负荷', shutdown)
        invalid = self.answer('空调调高八度')['reply']
        self.assertIn('不执行模拟', invalid)
        missing = self.answer('帮我优化空调策略')
        self.assertTrue(missing['needs_input'])

    def test_08_ablation_reports_four_historical_windows(self):
        reply = self.answer('物理先验的消融结果有什么作用边界？')['reply']
        for fact in ('2018H2', '2019H1', '2019H2', '2020H1', '1.470%',
                     '1.367%', '可解释性', '干预模拟'):
            self.assertIn(fact, reply)

    def test_qwen_rewrite_guard_checks_numbers_dates_and_disclaimer(self):
        baseline = ('峰值 130 MW，日期 2020-06-28；'
                    '数据剖面模拟结果，不代表真实城市节能结论。')
        same = ('日期 2020-06-28，峰值 130.0 MW；'
                '数据剖面模拟结果，不代表真实城市节能结论。')
        self.assertTrue(self.engine._rewrite_is_grounded(same, baseline, 'simulate'))
        self.assertFalse(self.engine._rewrite_is_grounded(
            same.replace('130.0', '131.0'), baseline, 'simulate'))
        self.assertFalse(self.engine._rewrite_is_grounded(
            '日期 2020-06-28，峰值 130 MW。', baseline, 'simulate'))

    def test_09_replay_intent_reports_supplementary_metrics(self):
        result = self.answer('封控期峰值校正和区间备用回放效果如何？')
        self.assertEqual(result['intent'], 'replay')
        for fact in ('2.254%', '12.05 MW', '91.75%', '90.97%', '866.00 MWh', '59.68%'):
            self.assertIn(fact, result['reply'])
        self.assertIn('/api/replay', result['reply'])


if __name__ == '__main__':
    unittest.main()
