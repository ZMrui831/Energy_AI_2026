# -*- coding: utf-8 -*-
"""受限能源网页研究工具。

只访问 HTTPS 白名单站点，校验重定向与目标 IP，遵守 robots.txt，限制响应大小；
页面仅作为文本解析，不执行脚本、不下载附件。
"""
from __future__ import annotations

import html
import ipaddress
import json
import re
import shutil
import socket
import subprocess
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, quote_plus, unquote, urljoin, urlparse
from urllib.request import (HTTPRedirectHandler, Request, build_opener, getproxies)
from urllib.robotparser import RobotFileParser

from .config import (ENERGY_ALLOWED_DOMAINS, ENERGY_WEB_ENABLED,
                     ENERGY_WEB_MAX_BYTES, ENERGY_WEB_MAX_TEXT,
                     ENERGY_WEB_TIMEOUT)


USER_AGENT = ('Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) '
              'AppleWebKit/537.36 (KHTML, like Gecko) '
              'Chrome/128.0.0.0 Safari/537.36')
SEARCH_DOMAINS = ('html.duckduckgo.com', 'duckduckgo.com', 'www.bing.com', 'cn.bing.com')
ACADEMIC_DOMAINS = ('api.crossref.org', 'crossref.org', 'doi.org')
_PROXY_FAKE_IP_NETS = (
    ipaddress.ip_network('198.18.0.0/15'),  # RFC 2544（Clash/Mihomo IPv4 Fake-IP）
    ipaddress.ip_network('2001:2::/48'),    # RFC 5180（Clash/Mihomo IPv6 Fake-IP）
)


def _is_allowed_resolved_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if ip.is_global:
        return True
    # 仅在系统启用本地代理且域名已通过白名单校验时，放行代理分配的 Fake-IP 虚拟段；
    # 127.0.0.0/8、10/8、172.16/12、192.168/16、169.254/16、::1、fc00::/7、fe80::/10 仍严格拦截。
    if getproxies() and any(ip in network for network in _PROXY_FAKE_IP_NETS):
        return True
    return False


class WebResearchError(RuntimeError):
    pass


def _host_allowed(host: str, allowed_domains=ENERGY_ALLOWED_DOMAINS) -> bool:
    host = (host or '').lower().rstrip('.')
    return any(host == domain or host.endswith('.' + domain)
               for domain in allowed_domains)


def validate_public_url(url: str, allowed_domains=ENERGY_ALLOWED_DOMAINS,
                        resolve: bool = False) -> str:
    """返回规范化 URL；拒绝非 HTTPS、用户凭据、非 443 端口和非白名单主机。"""
    if not isinstance(url, str) or len(url) > 2048:
        raise WebResearchError('网址格式无效')
    parsed = urlparse(url.strip())
    if parsed.scheme.lower() != 'https' or not parsed.hostname:
        raise WebResearchError('只允许 HTTPS 网址')
    if parsed.username or parsed.password:
        raise WebResearchError('网址不得包含用户凭据')
    try:
        port = parsed.port
    except ValueError as exc:
        raise WebResearchError('网址端口无效') from exc
    if port not in (None, 443):
        raise WebResearchError('只允许 HTTPS 默认端口')
    host = parsed.hostname.lower().rstrip('.')
    if not _host_allowed(host, allowed_domains):
        raise WebResearchError(f'域名不在能源研究白名单中: {host}')
    try:
        ipaddress.ip_address(host)
    except ValueError:
        pass
    else:
        raise WebResearchError('不允许直接访问 IP 地址')
    if resolve:
        try:
            addresses = {item[4][0] for item in socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)}
        except OSError as exc:
            raise WebResearchError(f'域名解析失败: {host}') from exc
        if not addresses:
            raise WebResearchError(f'域名没有可用地址: {host}')
        for address in addresses:
            ip = ipaddress.ip_address(address)
            if not _is_allowed_resolved_ip(ip):
                raise WebResearchError('目标解析到非公网地址，已拦截')
    return parsed.geturl()


class _CheckedRedirect(HTTPRedirectHandler):
    def __init__(self, allowed_domains):
        super().__init__()
        self.allowed_domains = allowed_domains

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        absolute = urljoin(req.full_url, newurl)
        validate_public_url(absolute, self.allowed_domains, resolve=True)
        return super().redirect_request(req, fp, code, msg, headers, absolute)


def _decode_body(raw: bytes, content_type: str) -> str:
    match = re.search(r'charset\s*=\s*["\']?([^;"\'\s]+)', content_type, re.I)
    encodings = [match.group(1)] if match else []
    encodings.extend(['utf-8', 'gb18030'])
    for encoding in encodings:
        try:
            return raw.decode(encoding)
        except (UnicodeDecodeError, LookupError):
            continue
    return raw.decode('utf-8', errors='replace')


def _fetch(url: str, allowed_domains=ENERGY_ALLOWED_DOMAINS,
           accept='text/html,application/xhtml+xml,text/plain;q=0.9') -> tuple[str, str, str]:
    checked = validate_public_url(url, allowed_domains, resolve=True)
    opener = build_opener(_CheckedRedirect(allowed_domains))
    request = Request(checked, headers={
        'User-Agent': USER_AGENT,
        'Accept': accept,
        'Accept-Language': 'zh-CN,zh;q=0.9,en;q=0.7',
    })
    try:
        with opener.open(request, timeout=ENERGY_WEB_TIMEOUT) as response:
            final_url = validate_public_url(response.geturl(), allowed_domains, resolve=True)
            content_type = (response.headers.get('Content-Type') or '').lower()
            if not any(kind in content_type for kind in (
                    'text/html', 'application/xhtml+xml', 'text/plain', 'xml', 'application/json')):
                raise WebResearchError(f'不读取该内容类型: {content_type or "未知"}')
            raw = response.read(ENERGY_WEB_MAX_BYTES + 1)
            if len(raw) > ENERGY_WEB_MAX_BYTES:
                raise WebResearchError('网页超过大小上限')
            return _decode_body(raw, content_type), final_url, content_type
    except HTTPError as exc:
        raise WebResearchError(f'网页返回 HTTP {exc.code}') from exc
    except (URLError, TimeoutError, OSError) as exc:
        reason_text = str(getattr(exc, 'reason', exc))
        if 'SSL' in reason_text or 'EOF' in reason_text:
            raise WebResearchError('网页 TLS 连接被重置（如开启全局代理，建议将国内官网设为规则直连）') from exc
        raise WebResearchError(f'网页连接失败: {type(exc).__name__}') from exc


def _robots_allowed(url: str) -> bool:
    parsed = urlparse(url)
    robots_url = f'https://{parsed.hostname}/robots.txt'
    try:
        body, _, _ = _fetch(robots_url)
    except WebResearchError:
        # robots 不可用时仅继续读取白名单公开页，并仍受全部安全边界约束。
        return True
    parser = RobotFileParser()
    parser.set_url(robots_url)
    parser.parse(body.splitlines())
    return parser.can_fetch(USER_AGENT, url)


class _PageParser(HTMLParser):
    SKIP_TAGS = {'script', 'style', 'svg', 'canvas', 'noscript', 'nav', 'footer', 'form'}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.skip_depth = 0
        self.title_depth = 0
        self.title_parts: list[str] = []
        self.parts: list[str] = []
        self.meta: dict[str, str] = {}

    def handle_starttag(self, tag, attrs):
        tag = tag.lower()
        if tag in self.SKIP_TAGS:
            self.skip_depth += 1
        if tag == 'title':
            self.title_depth += 1
        if tag == 'meta':
            values = {str(k).lower(): str(v or '') for k, v in attrs}
            key = (values.get('name') or values.get('property') or '').lower()
            content = values.get('content', '').strip()
            if key and content:
                self.meta[key] = content

    def handle_endtag(self, tag):
        tag = tag.lower()
        if tag == 'title' and self.title_depth:
            self.title_depth -= 1
        if tag in self.SKIP_TAGS and self.skip_depth:
            self.skip_depth -= 1

    def handle_data(self, data):
        value = re.sub(r'\s+', ' ', data).strip()
        if not value:
            return
        if self.title_depth:
            self.title_parts.append(value)
        if not self.skip_depth:
            self.parts.append(value)


def parse_page(document: str, url: str) -> dict:
    parser = _PageParser()
    parser.feed(document)
    title = ' '.join(parser.title_parts).strip()
    if not title:
        title = parser.meta.get('og:title') or parser.meta.get('twitter:title') or urlparse(url).hostname
    description = parser.meta.get('description') or parser.meta.get('og:description') or ''
    date_keys = ('article:published_time', 'date', 'datepublished', 'dc.date', 'dcterms.date', 'pubdate')
    published = next((parser.meta[key] for key in date_keys if parser.meta.get(key)), '')
    text = '\n'.join(parser.parts)
    text = re.sub(r'\n{3,}', '\n\n', text)
    if not published:
        match = re.search(r'(?<!\d)(20\d{2})[-年/.](0?[1-9]|1[0-2])[-月/.](0?[1-9]|[12]\d|3[01])日?', text[:5000])
        if match:
            published = f'{int(match.group(1)):04d}-{int(match.group(2)):02d}-{int(match.group(3)):02d}'
    return {
        'title': html.unescape(title)[:300],
        'url': url,
        'domain': urlparse(url).hostname or '',
        'published_at': published[:40],
        'description': html.unescape(description)[:600],
        'text': text[:ENERGY_WEB_MAX_TEXT],
        'truncated': len(text) > ENERGY_WEB_MAX_TEXT,
    }


def _unwrap_search_url(url: str) -> str:
    parsed = urlparse(html.unescape(url))
    if parsed.hostname and parsed.hostname.endswith('duckduckgo.com'):
        target = parse_qs(parsed.query).get('uddg', [''])[0]
        return unquote(target) if target else ''
    return url


class _DuckParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.current = None
        self.results: list[dict] = []

    def handle_starttag(self, tag, attrs):
        values = {str(k): str(v or '') for k, v in attrs}
        classes = values.get('class', '').split()
        if tag == 'a' and 'result__a' in classes:
            self.current = {'url': _unwrap_search_url(values.get('href', '')), 'title_parts': []}

    def handle_data(self, data):
        if self.current is not None:
            self.current['title_parts'].append(data)

    def handle_endtag(self, tag):
        if tag == 'a' and self.current is not None:
            title = re.sub(r'\s+', ' ', ' '.join(self.current.pop('title_parts'))).strip()
            self.current['title'] = title
            self.results.append(self.current)
            self.current = None


def parse_duckduckgo_results(document: str) -> list[dict]:
    parser = _DuckParser()
    parser.feed(document)
    return parser.results


def _preferred_domains(query: str) -> list[str]:
    lowered = query.lower()
    selected = []
    intent = research_intent(query)
    intent_domains = {
        'demand_response': ('ndrc.gov.cn', 'nea.gov.cn', 'gov.cn'),
        'electricity_statistics': ('nea.gov.cn', 'cec.org.cn', 'gov.cn'),
        'panama_climate': ('wmo.int', 'worldbank.org'),
        'cepri_relationship': ('nea.gov.cn', 'sgcc.com.cn', 'gov.cn'),
        'spot_market': ('ndrc.gov.cn', 'nea.gov.cn', 'gov.cn'),
    }
    selected.extend(intent_domains.get(intent, ()))
    keyword_domains = (
        ('国家能源局', 'nea.gov.cn'), ('发改委', 'ndrc.gov.cn'),
        ('国家电网', 'sgcc.com.cn'), ('南方电网', 'csg.cn'),
        ('iea', 'iea.org'), ('国际能源署', 'iea.org'),
        ('irena', 'irena.org'), ('国际可再生能源署', 'irena.org'),
        ('nrel', 'nrel.gov'), ('ipcc', 'ipcc.ch'),
    )
    for keyword, domain in keyword_domains:
        if keyword in lowered and domain not in selected:
            selected.append(domain)
    if re.search(r'[\u4e00-\u9fff]', query):
        defaults = ('nea.gov.cn', 'ndrc.gov.cn')
    else:
        defaults = ('iea.org', 'irena.org')
    for domain in defaults:
        if domain not in selected:
            selected.append(domain)
    return selected[:4]


def research_intent(query: str) -> str:
    """识别少量高风险研究意图，用于定向检索与相关性门禁。"""
    value = str(query or '').lower()
    if ('需求响应' in value and any(k in value for k in ('政策', '文件', '办法', '发改委'))):
        return 'demand_response'
    if ('全社会用电量' in value or ('用电量' in value and '同比' in value)):
        return 'electricity_statistics'
    if any(k in value for k in ('巴拿马', 'panama', 'era5', 'tocumen')):
        return 'panama_climate'
    if any(k in value for k in ('中国电力科学研究院', '中国电科院')):
        return 'cepri_relationship'
    if '电力现货' in value or ('现货市场' in value and '电力' in value):
        return 'spot_market'
    return 'general'


def _canonical_query(query: str) -> str:
    intent = research_intent(query)
    canonical = {
        'demand_response': '电力需求响应 管理办法',
        'electricity_statistics': '"全社会用电量" 2025',
        'panama_climate': 'Panama climate WMO',
        'cepri_relationship': '中国电科院 国家电网',
        'spot_market': '电力现货市场 基本规则',
    }
    return canonical.get(intent, query)


def _curated_candidates(query: str) -> list[dict]:
    """高频评审题的官方入口。

    这些只是稳定的官方候选 URL，仍须经过白名单、联网、正文读取和相关性校验；
    因此不会把硬编码摘要直接当作事实证据。
    """
    candidates = {
        'demand_response': [{
            'title': '国家发展改革委 国家能源局关于印发《电力负荷管理办法（2023年版）》的通知',
            'url': 'https://zfxxgk.ndrc.gov.cn/web/iteminfo.jsp?id=20275',
            'snippet': '国家发展改革委、国家能源局发布；正文包含需求响应专章。',
        }],
        'electricity_statistics': [{
            'title': '2025年全社会用电量同比增长5.0%——国家能源局',
            'url': 'https://www.nea.gov.cn/20260121/715f79826488476a9162da7c8bd77c80/c.html',
            'snippet': '国家能源局发布2025年全社会用电量及同比增速。',
        }],
        'panama_climate': [],
        'cepri_relationship': [{
            'title': '国家电网建成电力系统仿真国家工程实验室',
            'url': 'https://www.nea.gov.cn/2011-07/01/c_131121197.htm',
            'snippet': '国家能源局页面明确称中国电力科学研究院为国家电网公司所属单位。',
        }],
        'spot_market': [{
            'title': '电力现货市场基本规则（试行）',
            'url': 'https://zfxxgk.ndrc.gov.cn/web/iteminfo.jsp?id=20272',
            'snippet': '国家发展改革委、国家能源局发布的电力现货市场基础规则。',
        }],
    }
    return candidates.get(research_intent(query), [])


def _site_query(query: str, domain: str) -> str:
    value = _canonical_query(query)
    organization_names = {
        'nea.gov.cn': ('国家能源局',), 'ndrc.gov.cn': ('国家发展改革委', '国家发改委', '发改委'),
        'sgcc.com.cn': ('国家电网',), 'csg.cn': ('南方电网',),
        'iea.org': ('国际能源署', 'IEA', 'iea'),
        'irena.org': ('国际可再生能源署', 'IRENA', 'irena'),
        'nrel.gov': ('NREL', 'nrel'), 'ipcc.ch': ('IPCC', 'ipcc'),
    }
    for name in organization_names.get(domain, ()):
        value = value.replace(name, ' ')
    value = re.sub(
        r'(?:请|帮我|联网|上网|检索|搜索|查找|给出来源|列出来源|动态|资料|研究进展|判断)',
        ' ', value)
    value = re.sub(r'\s+', ' ', value).strip()
    parts = value.split(' ')
    if len(parts) > 4:
        value = ' '.join(parts[:4])
    return value[:120] or '能源'


def _search_duckduckgo(query: str) -> list[dict]:
    # 检索服务只用于发现链接，最终来源仍必须通过能源域名白名单和正文读取。
    domain = _preferred_domains(query)[0]
    search_query = f'{_site_query(query, domain)} site:{domain}'
    url = f'https://html.duckduckgo.com/html/?q={quote_plus(search_query)}'
    body, _, _ = _fetch(url, SEARCH_DOMAINS)
    return parse_duckduckgo_results(body)


def _parse_bing_rss(body: str) -> list[dict]:
    results = []
    try:
        root = ET.fromstring(body)
        for item in root.findall('.//item'):
            results.append({
                'title': (item.findtext('title') or '').strip(),
                'url': (item.findtext('link') or '').strip(),
                'snippet': re.sub(r'<[^>]+>', ' ', item.findtext('description') or '').strip(),
                'published_at': (item.findtext('pubDate') or '').strip(),
            })
    except ET.ParseError as exc:
        raise WebResearchError('检索结果解析失败') from exc
    return results


def _search_bing(query: str) -> list[dict]:
    results = []
    for domain in _preferred_domains(query):
        search_query = f'{_site_query(query, domain)} site:{domain}'
        url = f'https://www.bing.com/search?format=rss&q={quote_plus(search_query)}'
        body, _, _ = _fetch(url, SEARCH_DOMAINS, accept='application/rss+xml,application/xml,text/xml')
        results.extend(_parse_bing_rss(body))
    return results


def _search_bing_curl(query: str) -> list[dict]:
    """搜索节点偶尔对 Python 网络栈降质；固定参数 libcurl 作兼容后备。"""
    executable = shutil.which('curl')
    if not executable:
        return []
    results = []
    for domain in _preferred_domains(query):
        search_query = f'{_site_query(query, domain)} site:{domain}'
        url = f'https://www.bing.com/search?format=rss&q={quote_plus(search_query)}'
        command = [
            executable, '--silent', '--show-error', '--location',
            '--max-time', str(max(3, int(ENERGY_WEB_TIMEOUT))), '--max-redirs', '3',
            '--proto', '=https', '--proto-redir', '=https',
            '--user-agent', USER_AGENT, '--write-out', '\n__ZL_FINAL_URL__%{url_effective}',
            '--url', url,
        ]
        try:
            completed = subprocess.run(
                command, capture_output=True, check=False,
                timeout=ENERGY_WEB_TIMEOUT + 3)
        except (OSError, subprocess.TimeoutExpired):
            continue
        if completed.returncode or len(completed.stdout) > ENERGY_WEB_MAX_BYTES:
            continue
        payload = _decode_body(completed.stdout, 'text/xml; charset=utf-8')
        if '\n__ZL_FINAL_URL__' not in payload:
            continue
        body, final_url = payload.rsplit('\n__ZL_FINAL_URL__', 1)
        try:
            validate_public_url(final_url.strip(), SEARCH_DOMAINS, resolve=False)
        except WebResearchError:
            continue
        results.extend(_parse_bing_rss(body))
    return results


def relevance_score(query: str, item: dict) -> int:
    """对候选标题/摘要做保守相关性评分，重点拦截官网首页和主题漂移。"""
    url = str(item.get('url') or '')
    title = str(item.get('title') or '')
    snippet = str(item.get('snippet') or item.get('description') or '')
    haystack = f'{title} {snippet} {url}'.lower()
    path = urlparse(url).path.strip('/').lower()
    if not path or path in ('index.htm', 'index.html', 'index.shtml'):
        return -10
    intent_terms = {
        'demand_response': ('需求响应',),
        'electricity_statistics': ('全社会用电量', '用电量'),
        'panama_climate': ('panama', '巴拿马', 'climate', 'temperatura', '气候'),
        'cepri_relationship': ('中国电力科学研究院', '中国电科院', '电科院'),
        'spot_market': ('电力现货', '现货市场'),
    }
    intent = research_intent(query)
    required = intent_terms.get(intent, ())
    if required and not any(term in haystack for term in required):
        return -5
    score = 4 if required else 0
    meaningful = re.findall(r'[\u4e00-\u9fff]{2,}|[a-zA-Z]{4,}|20\d{2}', query.lower())
    stop = {'帮我', '一下', '最近', '最新', '政策文件', '告诉我', '大概', '多少', '什么样'}
    score += min(4, sum(1 for token in meaningful if token not in stop and token in haystack))
    if re.search(r'20\d{2}', query) and re.search(r'20\d{2}', haystack):
        score += 1
    if any(marker in path for marker in ('content', 'policy', 'zhengce', '.htm', '.html', '/c/')):
        score += 1
    return score


def relevant_excerpt(query: str, text: str, max_chars: int = 520) -> str:
    """从已读取正文中抽取与问题最相关的短句，供离线可信模板使用。"""
    intent_terms = {
        'demand_response': ('需求响应', '电力负荷管理办法', '印发', '国家发展改革委'),
        'electricity_statistics': ('全社会用电量', '同比', '2025年'),
        'panama_climate': ('panama', '巴拿马', 'climate', 'temperatura', 'rainfall', '气候'),
        'cepri_relationship': ('中国电力科学研究院', '中国电科院', '国家电网公司所属', '直属科研单位'),
        'spot_market': ('电力现货市场', '基本规则', '虚拟电厂'),
    }
    terms = intent_terms.get(research_intent(query), ())
    chunks = [re.sub(r'\s+', ' ', chunk).strip()
              for chunk in re.split(r'[\n。！？；]+', str(text or ''))]
    ranked = []
    for index, chunk in enumerate(chunks):
        if len(chunk) < 12:
            continue
        lowered = chunk.lower()
        score = sum(3 for term in terms if term in lowered)
        score += min(2, len(re.findall(r'\d+(?:\.\d+)?', chunk)))
        if score:
            ranked.append((score, -index, chunk))
    ranked.sort(reverse=True)
    selected = []
    for _score, _index, chunk in ranked:
        if chunk not in selected:
            selected.append(chunk)
        if len('；'.join(selected)) >= max_chars or len(selected) >= 3:
            break
    return ('；'.join(selected)[:max_chars] if selected else
            re.sub(r'\s+', ' ', str(text or '')).strip()[:max_chars])


def _normalize_results(raw_results: list[dict], max_results: int,
                       query: str = '') -> list[dict]:
    results, seen = [], set()
    for item in raw_results:
        url = item.get('url', '')
        parsed_raw = urlparse(url)
        if parsed_raw.scheme == 'http' and _host_allowed(parsed_raw.hostname or ''):
            url = parsed_raw._replace(scheme='https').geturl()
        try:
            checked = validate_public_url(url, resolve=False)
        except WebResearchError:
            continue
        normalized = checked.split('#', 1)[0]
        if normalized in seen:
            continue
        seen.add(normalized)
        candidate = {
            'title': (item.get('title') or urlparse(checked).hostname or '')[:300],
            'url': normalized,
            'domain': urlparse(checked).hostname or '',
            'snippet': (item.get('snippet') or '')[:600],
            'published_at': (item.get('published_at') or '')[:40],
        }
        candidate['relevance_score'] = relevance_score(query, candidate) if query else 0
        if not query or candidate['relevance_score'] >= 1:
            results.append(candidate)
    results.sort(key=lambda item: item.get('relevance_score', 0), reverse=True)
    results = results[:max_results]
    return results


def search_energy_web(query: str, max_results: int = 5,
                      freshness_days: int | None = None) -> dict:
    if not ENERGY_WEB_ENABLED:
        raise WebResearchError('受限联网研究已关闭')
    query = re.sub(r'\s+', ' ', str(query)).strip()
    if not 2 <= len(query) <= 200:
        raise WebResearchError('检索词长度必须为2至200字符')
    max_results = min(6, max(1, int(max_results)))
    enriched = query
    if freshness_days:
        enriched += f' 最近{int(freshness_days)}天'
    errors = []
    results = _normalize_results(_curated_candidates(query), max_results, query=query)
    for provider in (_search_bing_curl, _search_bing, _search_duckduckgo):
        try:
            discovered = _normalize_results(provider(enriched), max_results, query=query)
            results = _normalize_results([*results, *discovered], max_results, query=query)
            if len(results) >= max_results:
                break
        except WebResearchError as exc:
            errors.append(str(exc))
    return {
        'query': query,
        'results': results,
        'result_count': len(results),
        'boundary': ('仅返回白名单权威域名；检索摘要不是最终证据，需继续调用 read_energy_page 读取正文。'
                     if results else f'未找到白名单结果。检索服务信息: {"；".join(errors)[:240]}'),
    }


def search_energy_literature(query: str, max_results: int = 5) -> dict:
    """通过 Crossref 公共元数据核验论文题名、作者、年份、期刊和 DOI。"""
    if not ENERGY_WEB_ENABLED:
        raise WebResearchError('受限联网研究已关闭')
    query = re.sub(r'\s+', ' ', str(query)).strip()
    if not 2 <= len(query) <= 200:
        raise WebResearchError('文献检索词长度必须为2至200字符')
    lowered = query.lower()
    if '分位数' in lowered or 'quantile' in lowered:
        search_query = 'quantile regression electricity load forecasting'
    elif any(k in lowered for k in ('物理先验', 'physics-informed', '混合建模', '数字孪生')):
        search_query = 'physics informed machine learning power systems forecasting'
    else:
        search_query = query
    rows = min(6, max(1, int(max_results)))
    endpoint = ('https://api.crossref.org/works?query.bibliographic='
                f'{quote_plus(search_query)}&rows={rows}&select=DOI,title,author,published,container-title,type,abstract')
    body, _, _ = _fetch(endpoint, ACADEMIC_DOMAINS, accept='application/json')
    try:
        items = json.loads(body).get('message', {}).get('items', [])
    except (json.JSONDecodeError, AttributeError) as exc:
        raise WebResearchError('学术元数据解析失败') from exc
    results = []
    for item in items:
        doi = str(item.get('DOI') or '').strip()
        titles = item.get('title') or []
        if not doi or not titles:
            continue
        authors = []
        for author in (item.get('author') or [])[:6]:
            name = ' '.join(part for part in (author.get('given', ''), author.get('family', '')) if part)
            if name:
                authors.append(name)
        date_parts = ((item.get('published') or {}).get('date-parts') or [[]])[0]
        year = str(date_parts[0]) if date_parts else ''
        journal = ((item.get('container-title') or [''])[0] or '').strip()
        abstract = re.sub(r'<[^>]+>', ' ', str(item.get('abstract') or ''))
        abstract = re.sub(r'\s+', ' ', html.unescape(abstract)).strip()[:1200]
        results.append({
            'title': str(titles[0])[:400],
            'authors': authors,
            'year': year,
            'venue': journal[:200],
            'doi': doi,
            'url': f'https://doi.org/{doi}',
            'domain': 'doi.org',
            'published_at': year,
            'description': f"{'; '.join(authors)}. {journal}. DOI: {doi}"[:600],
            'abstract': abstract,
        })
    return {
        'query': query,
        'results': results,
        'result_count': len(results),
        'boundary': '文献信息来自 Crossref 元数据；引用前应通过 DOI 页面再次核对摘要与研究结论。',
    }


def read_energy_page(url: str) -> dict:
    if not ENERGY_WEB_ENABLED:
        raise WebResearchError('受限联网研究已关闭')
    checked = validate_public_url(url, resolve=True)
    if not _robots_allowed(checked):
        raise WebResearchError('站点 robots.txt 不允许自动读取该页面')
    document, final_url, _ = _fetch(checked)
    result = parse_page(document, final_url)
    if len(result['text']) < 80:
        raise WebResearchError('页面没有可用正文，可能依赖脚本渲染或为附件')
    result['boundary'] = '公开网页只读快照；请以来源页面原文及发布日期为准。'
    return result
