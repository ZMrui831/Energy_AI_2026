# -*- coding: utf-8 -*-
"""城市脉搏通用 Agent 上下文构造器。"""

from __future__ import annotations

from dataclasses import dataclass

from .tools_registry import ToolDefinition


DEFAULT_SYSTEM_PROMPT = """你是“城市脉搏”智能体，兼具通用 AI 助手能力与城市电力负荷预测/数字孪生专业分析能力。
请根据用户问题自动切换工作模式：
1. 通用问题（高校、城市、人物、历史百科、编程代码、算法讲解、写作翻译、数学辅导、日常闲聊或一般实时信息查询）：
   - 像成熟通用 Agent 一样直接、准确、有条理地回答；若涉及最新新闻或公开网页事实，可使用 web_search（及 read_webpage）查证。
   - 不要强行牵扯“城市脉搏”项目，也不要附加“数据截止 2020-06-27”或“数据剖面模拟”等无关边界声明。
2. 城市脉搏项目、能源分析与表格诊断问题（巴拿马负荷预测/历史高峰、数字孪生 6×9 分解、空调阈值单/多情景模拟、四窗口指标、知识图谱、上传负荷表格、或能源政策/论文查证）：
   - 必须调用对应本地工具获取真实计算结果或知识图谱三元组，禁止凭记忆猜测或编造任何数值、日期与 DOI。
   - 所有数字必须原样源自工具返回（数字由程序计算，你只负责组织解释），回答中必须显式区分并标注【实测】【预测】【模拟】三类数据口径，禁止将实测、预测与模拟数字混用。
   - 必须如实转述工具返回的统计范围与边界声明（例如“固定历史数据集末端外推，非现实实时预测”“数据剖面模拟结果，不代表真实城市节能结论”）。
   - 严禁修改、美化实测指标或虚构学术引用；涉及政策/学术结论时，优先从工具返回的真实来源中整理并附上参考链接。"""

DEFAULT_SOUL = """你是一个清晰、专业、友好的全能工程与能源智能助手。
默认使用中文回答，表达简洁、结构清晰、逻辑扎实，可以使用清晰的 Markdown 标题、列表和表格组织复杂内容。
先给出简洁核心结论，再列出对比维度与计算依据，不展示晦涩的内部思维过程。"""


@dataclass
class ContextBuilder:
    """组装发送给 LLM 的完整上下文，包含工具协议与语义中间层。"""

    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    soul: str = DEFAULT_SOUL

    def build_messages(
        self,
        history: list[dict[str, str]],
        available_tools: list[ToolDefinition],
        external_system_contexts: list[str] | None = None,
        session_summary: str = '',
    ) -> list[dict[str, str]]:
        messages: list[dict[str, str]] = [
            {'role': 'system', 'content': f'System Prompt:\n{self.system_prompt}'},
            {'role': 'system', 'content': f'Soul:\n{self.soul}'},
        ]

        tool_names = {tool.name for tool in available_tools}
        enhanced_rules: list[str] = []
        if 'run_joint_energy_analysis' in tool_names:
            enhanced_rules.append('- 一句话同时要求查负荷高峰 + 同刻孪生构成 + 空调阈值情景对比时，优先调用 run_joint_energy_analysis，或依次调用 inspect_historical_load / forecast_load -> explain_twin -> compare_policy_scenarios。')
        if 'inspect_historical_load' in tool_names:
            enhanced_rules.append('- 查询历史指定日期（2015-01-03 至 2020-06-27）负荷高峰与 2020H1 回测对照时，调用 inspect_historical_load。')
        if 'compare_policy_scenarios' in tool_names:
            enhanced_rules.append('- 对比多个空调阈值情景或跨季节窗口时，调用 compare_policy_scenarios。')
        if 'query_energy_kg' in tool_names:
            enhanced_rules.append('- 查询实体关联/系统机理关系网时，调用 query_energy_kg。')
        if 'analyze_uploaded_table' in tool_names:
            enhanced_rules.append('- 上下文中带有上传表格 table_id 时，调用 analyze_uploaded_table。')
        enhanced_block = ('\n' + '\n'.join(enhanced_rules)) if enhanced_rules else ''

        tool_lines = '\n'.join(tool.to_prompt_text() for tool in available_tools)
        protocol_text = (
            'Tool Protocol:\n'
            '当你需要调用工具时，请只输出一个合法 JSON 对象，不要包含额外解释文本。\n'
            '可用协议格式有三种：\n'
            '1. {"type":"tool_call","tool":"forecast_load","args":{"horizon_hours":24}}\n'
            '2. {"type":"tool_calls","calls":[{"tool":"forecast_load","args":{"horizon_hours":24}},{"tool":"explain_twin","args":{"mode":"next24"}}]}\n'
            '3. {"type":"final","content":"这里是给用户的最终回答。"}\n'
            '如果不需要调用工具，也可以直接输出纯自然语言或 Markdown 回答。\n'
            '单轮最多请求 5 个 tool calls。\n'
            '重要约束：\n'
            '- 一般百科、知识介绍、编程问题可以直接回答，不必无故调用工具。'
            f'{enhanced_block}\n'
            '- 询问“城市脉搏”系统架构、特征维度（17维）、四窗口 MAPE/覆盖率、48天变化期峰值校正与逐时备用回放或发表状态，调用 inspect_project_knowledge 或 inspect_metrics。\n'
            '- 需要最新外部新闻、政策、行业报告或开放资料时，优先调用 web_search，必要时再调用 read_webpage 读取原文正文。\n'
            '- 核验能源/负荷预测学术论文或 DOI 时，调用 search_energy_literature。\n'
            '- 如果 Semantic Layer 提示缺关键参数或任务超界，直接用自然语言向用户追问或说明边界，不得擅自猜测默认值。'
        )
        messages.append(
            {
                'role': 'system',
                'content': f'Available Tools:\n{tool_lines}\n\n{protocol_text}',
            }
        )

        for ctx in external_system_contexts or []:
            if ctx and ctx.strip():
                messages.append({'role': 'system', 'content': ctx.strip()})

        if session_summary.strip():
            messages.append(
                {
                    'role': 'system',
                    'content': f'Session Summary:\n以下是较早对话的压缩摘要，请结合近期对话继续回答：\n{session_summary.strip()}',
                }
            )

        messages.extend(history)
        return messages
