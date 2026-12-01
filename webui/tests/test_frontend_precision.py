"""前端数值精度回归检查。"""

from pathlib import Path
import re
import unittest


ROOT = Path(__file__).resolve().parents[1]
APP_JS = ROOT / 'frontend' / 'static' / 'js' / 'app.js'
INDEX_HTML = ROOT / 'frontend' / 'index.html'


class FrontendPrecisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = APP_JS.read_text(encoding='utf-8')

    def test_interval_width_is_rounded_to_one_decimal(self):
        self.assertIn("Number((hi[i] - lo[i]).toFixed(1))", self.source)
        self.assertNotRegex(
            self.source,
            re.compile(r"=>\s*hi\[i\]\s*-\s*lo\[i\]"),
        )

    def test_interval_width_preserves_missing_values(self):
        self.assertIn("hi[i] === null || hi[i] === undefined", self.source)
        self.assertRegex(
            self.source,
            re.compile(r"hi\[i\] === undefined\s*\n\s*\? null"),
        )

    def test_numeric_chart_series_use_value_formatters(self):
        formatter_count = self.source.count('valueFormatter: formatMw')
        self.assertGreaterEqual(formatter_count, 11)
        self.assertIn('valueFormatter: formatMw', self.source)
        self.assertIn('valueFormatter: formatMwPrecise', self.source)
        self.assertIn('valueFormatter: formatPercent', self.source)
        html = INDEX_HTML.read_text(encoding='utf-8')
        sim_section = html.split('<section v-if="tab===\'sim\'"', 1)[1].split('</section>', 1)[0]
        self.assertNotIn('MWh', sim_section)

    def test_frontend_script_has_cache_busting_version(self):
        html = INDEX_HTML.read_text(encoding='utf-8')
        self.assertIn('/static/js/app.js?v=20261201-replay-v4', html)
        self.assertIn('/static/css/style.css?v=20261201-replay-v4', html)
        self.assertIn('/api/replay', self.source)
        self.assertIn('id="replayMainChart"', html)
        self.assertIn('class="agent-scroll-area"', html)
        self.assertIn('class="agent-dock-bottom"', html)
        self.assertIn('renderMarkdown', self.source)
        self.assertIn('/api/agent/stream', self.source)
        self.assertIn('/api/agent/upload_table', self.source)

    def test_proposal_alignment_controls_present(self):
        html = INDEX_HTML.read_text(encoding='utf-8')
        self.assertIn("loadForecast('next24')", html)
        self.assertIn('toggleRawQuantiles()', html)
        self.assertIn('toggleYAxisScale()', html)
        self.assertIn('showScorecard', html)
        self.assertIn('min="-3" max="4"', html)
        self.assertIn("loadSim(undefined,'winter')", html)
        self.assertIn('14 项工具', html)
        self.assertIn('<i>KB</i>', html)
        self.assertIn('<i>LT</i>', html)
        self.assertIn('<i>TM</i>', html)
        self.assertIn('<i>KG</i>', html)
        self.assertIn('min="2015-01-03" max="2020-06-27"', html)


if __name__ == '__main__':
    unittest.main()
