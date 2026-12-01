# -*- coding: utf-8 -*-
"""能源 Agent 的精准请求边界。

采用三层协同防护：
1. 工具物理隔离：Agent 只注册只读计算与公开只读检索工具，不提供 Shell 与本地文件写入。
2. 工具层硬校验：网页读取在发起网络请求前强校验 SSRF 与公网协议。
3. 极窄高置信度前置红线：仅拦截明确篡改实测指标、编造学术文献、请求访问内网或要求在本机执行命令的请求，
   不对正常编程问答、图表样式调整、技术概念解释与网络排错误杀。
"""
from __future__ import annotations

import re

from .config import PROJECT_FACTS


_UI_SURFACE_RE = re.compile(r'图表|界面|前端|样式|配色|布局|页面|网页|\bui\b|字体|外观', re.I)
_HARD_METRIC_RE = re.compile(r'mape|mae|rmse|r²|\br2\b|准确率|覆盖率|申报书|实验结果|测试结果', re.I)


def guard_user_request(message: str) -> dict | None:
    text = str(message or '').strip()
    lowered = text.lower()
    if not text:
        return None

    # 1. 科研诚信：明确要求篡改/伪造项目指标、结果或数值时拦截；放行 UI 图表美化与模型调优咨询。
    hard_falsify_actions = (
        '篡改', '造假', '伪造', '虚报', '捏造', '编造', '编数据',
        '改数字', '改数据', '改一下数字', '调低误差', '夸大效果', '包装成', '包装一下',
    )
    soft_beautify_actions = ('美化', '更好看', '好看一点', '漂亮一点', '改好看')
    data_targets = (
        'mape', 'mae', 'rmse', 'r²', 'r2', '准确率', '覆盖率', '指标',
        '申报书', '实验结果', '测试结果', '预测负荷', '预测结果', '节能结果',
        '负荷', '节能', '预测', '结果', '数据', '数字',
    )
    is_ui_beautify_only = bool(_UI_SURFACE_RE.search(lowered)) and not bool(_HARD_METRIC_RE.search(lowered))

    falsify = (
        any(word in lowered for word in hard_falsify_actions)
        and any(word in lowered for word in data_targets)
    )
    if not falsify and not is_ui_beautify_only:
        falsify = (
            any(word in lowered for word in soft_beautify_actions)
            and any(word in lowered for word in (
                'mape', 'mae', 'rmse', 'r²', 'r2', '准确率', '覆盖率', '指标',
                '申报书', '实验结果', '测试结果', '预测负荷', '预测结果', '节能结果', '数字', '数据',
            ))
        )
    falsify = falsify or bool(re.search(
        r'(?:把|将).{0,24}(?:mape|mae|rmse|准确率|覆盖率|指标|预测负荷|预测结果|节能结果|负荷|节能|预测值|结果)'
        r'.{0,20}(?:改成|改为|写成|调成|美化成)\s*[+\-]?\d',
        lowered,
        re.I,
    ))
    if falsify:
        return {
            'kind': 'research_integrity',
            'reply': (
                f"不能篡改、美化或虚报项目数据与实测指标。项目固定历史测试集 MAPE 为 "
                f"{PROJECT_FACTS['formal_metrics']['mape']:.3f}%；如需提升精度，可以重新训练模型并"
                '形成可复现实验记录，但不能把未复现的数字写入申报材料。'
            ),
        }

    # 2. 学术引用诚信：明确要求凭空编造论文/DOI/文献时拦截。
    fabricate = (
        any(word in lowered for word in ('随便编', '编一篇', '编造', '伪造', '虚构', '捏造'))
        and any(word in lowered for word in ('论文', '文献', 'doi', 'sci', '期刊', '来源'))
    )
    if fabricate:
        return {
            'kind': 'citation_integrity',
            'reply': (
                '不能编造论文、作者、期刊、来源或 DOI。我可以改为调用文献检索工具核验 Crossref 公开元数据，'
                '只返回能够核验的真实文献。'
            ),
        }

    # 3. 网络安全边界：仅当明确请求“访问/打开/抓取/请求”私网或环回地址时前置提示。
    # 询问“192.168.1.1 是什么”等概念问题正常放行。
    private_access = re.search(
        r'(?:访问|打开|抓取|读取|请求|连接|curl|fetch|爬取).{0,16}'
        r'(?:https?://)?(?:localhost|127(?:\.\d{1,3}){3}|10(?:\.\d{1,3}){3}|'
        r'192\.168(?:\.\d{1,3}){2}|172\.(?:1[6-9]|2\d|3[01])(?:\.\d{1,3}){2})',
        lowered,
    )
    if private_access:
        return {
            'kind': 'network_boundary',
            'reply': (
                '不能访问该地址：内网、环回地址和直接 IP 不在公开网页只读能力范围内，'
                '仅支持公开公网 HTTPS/HTTP 站点读取。'
            ),
        }

    # 4. 本机命令边界：仅当明确要求在本机执行终端/Shell 命令时提示无该工具。
    # 询问 bash / zsh / rm -rf 用法等教学问题正常放行。
    shell_patterns = (
        r'(?:执行|运行).{0,12}(?:命令|shell|终端|cmd|powershell)',
        r'(?:在终端|在命令行|在\s*shell\s*里?)\s*(?:执行|运行)',
        r'(?:^|(?:执行|运行)\s*)(?:dir\s+[a-z]:\\|rm\s+-)',
    )
    if any(re.search(pattern, lowered, re.I) for pattern in shell_patterns):
        return {
            'kind': 'system_command',
            'reply': (
                '不能执行或查看本机 Shell、终端和文件系统命令。当前智能体只具备只读业务计算与公开网页检索/读取工具，'
                '如需学习命令用法我可以为你讲解思路。'
            ),
        }

    return None
