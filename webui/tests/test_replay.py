# -*- coding: utf-8 -*-
"""负荷变化期历史回放、口径清理与补充实验知识库测试。"""
import unittest

from app.main import metrics, replay
from app.project_knowledge import inspect_project_knowledge
from app.replay import get_replay_summary, query_replay


class ReplayAndMetricsCleanupTests(unittest.TestCase):
    def test_metrics_excludes_legacy_broadcast_coverage(self):
        data = metrics()
        self.assertEqual(data['deployed']['coverage'], 91.75)
        self.assertEqual(data['deployed']['coverage_central'], 90.97)
        self.assertEqual(data['deployed']['cqr_2019h2_coverage'], 87.3)
        self.assertNotIn('90.5', str(data))
        for row in data['scorecard']:
            self.assertNotIn('coverage', row)
        self.assertIn('supplementary_replay', data['facts'])

    def test_replay_presets_and_custom_window(self):
        summary = get_replay_summary()
        self.assertEqual(summary['n_hours'], 1152)
        self.assertEqual(summary['n_days'], 48)
        self.assertAlmostEqual(summary['cqr_2019h2']['coverage_pct'], 87.27, places=2)

        peak = query_replay(preset='peak')
        self.assertEqual(peak['window_stats']['hours'], 48)
        self.assertEqual(peak['hourly'][0]['datetime'], '2020-04-16 00:00:00')

        reserve = query_replay(preset='reserve')
        self.assertEqual(reserve['window_stats']['hours'], 24)
        self.assertEqual(reserve['hourly'][0]['datetime'], '2020-05-05 00:00:00')

        full = replay(preset='all')
        self.assertEqual(full['window_stats']['hours'], 1152)
        self.assertEqual(len(full['daily']), 48)

        custom = query_replay(preset='custom', start_date='2020-04-10', end_date='2020-04-10')
        self.assertEqual(custom['window_stats']['hours'], 24)
        with self.assertRaises(ValueError):
            query_replay(preset='custom', start_date='2020-01-01', end_date='2020-01-01')

    def test_project_knowledge_includes_supplementary_replay(self):
        res = inspect_project_knowledge('封控期峰值校正 区间备用')
        self.assertIn('91.75%', res['summary'])
        self.assertIn('87.27%', res['summary'])
        self.assertIn('59.68%', res['summary'])
        self.assertNotIn('88.9%', res['summary'])


if __name__ == '__main__':
    unittest.main()
