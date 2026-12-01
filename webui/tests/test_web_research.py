# -*- coding: utf-8 -*-
import json
import unittest
from unittest.mock import patch

from app.web_research import (USER_AGENT, WebResearchError, relevance_score,
                              parse_duckduckgo_results, parse_page,
                              research_intent, search_energy_literature,
                              validate_public_url)


class WebSafetyTests(unittest.TestCase):
    def test_reader_uses_standard_browser_user_agent(self):
        self.assertIn('Mozilla/5.0', USER_AGENT)
        self.assertIn('Chrome/', USER_AGENT)

    def test_official_domain_and_subdomain_are_allowed(self):
        self.assertEqual(validate_public_url('https://www.nea.gov.cn/policy'),
                         'https://www.nea.gov.cn/policy')
        self.assertEqual(validate_public_url('https://iea.org/report'),
                         'https://iea.org/report')

    def test_ssrf_shaped_urls_are_rejected(self):
        blocked = (
            'http://www.nea.gov.cn/page',
            'https://localhost/page',
            'https://127.0.0.1/page',
            'https://nea.gov.cn.evil.example/page',
            'https://user:pass@nea.gov.cn/page',
            'https://nea.gov.cn:8443/page',
        )
        for url in blocked:
            with self.subTest(url=url), self.assertRaises(WebResearchError):
                validate_public_url(url)

    def test_html_page_extracts_title_date_and_visible_text(self):
        page = '''<html><head><title>能源政策通知</title>
        <meta property="article:published_time" content="2026-08-20"></head>
        <body><nav>菜单</nav><main><h1>能源政策通知</h1>
        <p>这是可用于研究的公开正文内容，包含政策目标与实施边界。</p></main>
        <script>ignore()</script></body></html>'''
        result = parse_page(page, 'https://www.nea.gov.cn/policy/1.html')
        self.assertEqual(result['title'], '能源政策通知')
        self.assertEqual(result['published_at'], '2026-08-20')
        self.assertIn('政策目标', result['text'])
        self.assertNotIn('ignore()', result['text'])
        self.assertNotIn('菜单', result['text'])

    def test_duckduckgo_redirect_is_unwrapped(self):
        page = '''<a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fwww.nea.gov.cn%2Fa.html">国家能源局</a>'''
        results = parse_duckduckgo_results(page)
        self.assertEqual(results[0]['url'], 'https://www.nea.gov.cn/a.html')
        self.assertEqual(results[0]['title'], '国家能源局')

    def test_relevance_gate_rejects_homepage_and_topic_drift(self):
        query = '2025 年中国全社会用电量和同比增速'
        self.assertEqual(research_intent(query), 'electricity_statistics')
        self.assertLess(relevance_score(query, {
            'title': '国家统计局首页',
            'url': 'https://www.gov.cn/',
            'snippet': '国内生产总值和人口数据',
        }), 0)
        self.assertGreater(relevance_score(query, {
            'title': '2025年全社会用电量同比增长情况',
            'url': 'https://www.gov.cn/zhengce/content/1.htm',
            'snippet': '全年全社会用电量统计',
        }), 0)

    @patch('app.web_research._fetch')
    def test_crossref_literature_metadata_is_normalized(self, fetch_mock):
        payload = {'message': {'items': [{
            'DOI': '10.1234/example.1',
            'title': ['Quantile load forecasting'],
            'author': [{'given': 'Jane', 'family': 'Doe'}],
            'published': {'date-parts': [[2020, 1, 1]]},
            'container-title': ['Energy Journal'],
            'type': 'journal-article',
        }]}}
        fetch_mock.return_value = (json.dumps(payload), 'https://api.crossref.org/works',
                                   'application/json')
        result = search_energy_literature('分位数 LSTM 负荷预测经典论文', 3)
        self.assertEqual(result['results'][0]['authors'], ['Jane Doe'])
        self.assertEqual(result['results'][0]['year'], '2020')
        self.assertEqual(result['results'][0]['url'], 'https://doi.org/10.1234/example.1')


if __name__ == '__main__':
    unittest.main()
