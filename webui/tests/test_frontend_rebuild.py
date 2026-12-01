"""城市脉搏新口径与视觉约束的静态回归检查。"""

import csv
from pathlib import Path
import re
import unittest


ROOT = Path(__file__).resolve().parents[1]
HTML = (ROOT / 'frontend' / 'index.html').read_text(encoding='utf-8')
JS = (ROOT / 'frontend' / 'static' / 'js' / 'app.js').read_text(encoding='utf-8')
CSS = (ROOT / 'frontend' / 'static' / 'css' / 'style.css').read_text(encoding='utf-8')
CONFIG = (ROOT / 'app' / 'config.py').read_text(encoding='utf-8')


class UrbanPulseRebuildTests(unittest.TestCase):
    def test_brand_and_panama_scope(self):
        self.assertIn('<title>城市脉搏', HTML)
        self.assertIn('巴拿马', HTML)
        self.assertNotIn('智孪负荷', HTML)
        self.assertNotIn('阿根廷', HTML)

    def test_new_metrics_are_backend_owned(self):
        for value in ('1.367', '1.470', '91.75', '90.97', '87.27', '0.685', '0.5054', '1.846'):
            self.assertIn(value, CONFIG)
        self.assertIn("'input_dim': 17", CONFIG)
        self.assertIn('systemFacts.value = r.facts', JS)
        self.assertIn("metricList.value = [", JS)
        self.assertNotIn('90.5%', HTML)
        self.assertNotIn('sjtu', (HTML + JS).lower())
        self.assertIn("id: 'replay'", JS)
        self.assertIn("tab==='replay'", HTML)

    def test_prediction_csv_is_bundled(self):
        path = ROOT / 'cache' / 'predictions_2020H1.csv'
        with path.open(encoding='utf-8') as source:
            rows = list(csv.DictReader(source))
        self.assertEqual(len(rows), 4273)
        self.assertEqual(
            list(rows[0]),
            ['datetime', 'y', 'q10_old', 'q50_old', 'q90_old', 'q50_corr', 'L_new', 'U_new'],
        )

    def test_any_forecast_curve_point_links_to_twin(self):
        self.assertIn("params.componentType === 'markPoint'", JS)
        self.assertIn("params.componentType === 'series'", JS)
        self.assertIn("Number.isInteger(params.dataIndex)", JS)
        self.assertIn("goDtFromForecast(cats[index])", JS)
        self.assertNotIn('dom.onclick', JS)
        self.assertIn('点击实测或预测曲线上的任意时点', HTML)

    def test_visual_rules(self):
        self.assertIn('--red:#c00000', CSS)
        self.assertIn('--soft:#f2f2f2', CSS)
        self.assertIsNone(re.search(r'(?:linear|radial)-gradient', CSS))
        self.assertFalse(any(0x1F300 <= ord(char) <= 0x1FAFF for char in HTML + JS + CSS))

    def test_required_disclaimer(self):
        phrase = '数据剖面模拟结果，不代表真实城市节能结论'
        self.assertIn(phrase, HTML)
        self.assertIn(phrase, CONFIG)


if __name__ == '__main__':
    unittest.main()
