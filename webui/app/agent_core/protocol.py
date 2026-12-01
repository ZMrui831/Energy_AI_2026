# -*- coding: utf-8 -*-
"""Tool call 协议解析（支持标准 JSON 信封与 DeepSeek DSML 标签兜底）。"""

from __future__ import annotations

from dataclasses import dataclass
import json
import re


class ProtocolError(Exception):
    """协议解析失败。"""


@dataclass(frozen=True)
class ToolCall:
    tool: str
    args: dict[str, object]


@dataclass(frozen=True)
class FinalPayload:
    content: str


@dataclass(frozen=True)
class ToolCallsPayload:
    calls: list[ToolCall]


_DSML_MARKER_RE = re.compile(r'<[｜|]+\s*DSML\s*[｜|]+')
_DSML_INVOKE_RE = re.compile(
    r'<[｜|]+\s*DSML\s*[｜|]+\s*invoke\s+name=["\']([^"\']+)["\'][^>]*>(.*?)(?:</[｜|]+\s*DSML\s*[｜|]+\s*invoke>|(?=<[｜|]+\s*DSML\s*[｜|]+\s*invoke)|\Z)',
    re.DOTALL,
)
_DSML_PARAM_RE = re.compile(
    r'<[｜|]+\s*DSML\s*[｜|]+\s*parameter\s+name=["\']([^"\']+)["\'](?:\s+string=["\'](true|false)["\'])?[^>]*>(.*?)(?:</[｜|]+\s*DSML\s*[｜|]+\s*parameter>|\Z)',
    re.DOTALL,
)


def parse_model_output(content: str) -> FinalPayload | ToolCallsPayload:
    """解析模型输出；支持 JSON 协议、DeepSeek DSML 协议与普通自然语言。"""
    stripped = str(content or '').strip()
    if _DSML_MARKER_RE.search(stripped):
        dsml_payload = _extract_dsml_payload(stripped)
        if dsml_payload is not None:
            return dsml_payload
        raise ProtocolError('检测到 DSML 工具调用标签，但未能解析为合法工具参数。')

    payload = extract_protocol_payload(stripped)
    if payload is None:
        if _looks_like_protocol(stripped):
            raise ProtocolError('模型输出看起来是协议 JSON，但无法解析为合法对象。')
        return FinalPayload(content=stripped)
    return _unwrap_nested_final(payload)


def _parse_dsml_value(raw_val: str, string_flag: str | None) -> object:
    val = raw_val.strip()
    if string_flag == 'true':
        return val
    try:
        return json.loads(val)
    except json.JSONDecodeError:
        return val


def _extract_dsml_payload(content: str) -> ToolCallsPayload | None:
    """兼容 DeepSeek V3.2 模型偶发输出的全角 <｜DSML｜invoke> 工具调用文本。"""
    calls: list[ToolCall] = []
    for invoke_match in _DSML_INVOKE_RE.finditer(content):
        invoke_name = invoke_match.group(1).strip()
        body = invoke_match.group(2)
        params: dict[str, object] = {}
        for p_match in _DSML_PARAM_RE.finditer(body):
            p_name = p_match.group(1).strip()
            p_str_flag = p_match.group(2)
            p_val = _parse_dsml_value(p_match.group(3), p_str_flag)
            params[p_name] = p_val

        if invoke_name == 'tool_calls' and isinstance(params.get('calls'), list):
            for item in params['calls']:
                if isinstance(item, dict):
                    calls.append(validate_tool_call(item))
        elif invoke_name == 'tool_call' and isinstance(params.get('tool'), str):
            raw_args = params.get('args', {})
            if not isinstance(raw_args, dict):
                raw_args = {}
            calls.append(ToolCall(tool=str(params['tool']).strip(), args=raw_args))
        else:
            if set(params.keys()) == {'args'} and isinstance(params['args'], dict):
                call_args = dict(params['args'])
            else:
                call_args = params
            calls.append(ToolCall(tool=invoke_name, args=call_args))

    if not calls:
        return None
    if len(calls) > 5:
        calls = calls[:5]
    return ToolCallsPayload(calls=calls)


def _unwrap_nested_final(payload: FinalPayload | ToolCallsPayload) -> FinalPayload | ToolCallsPayload:
    """兼容模型把 final JSON 包进 final.content 文本里的情况。"""
    if not isinstance(payload, FinalPayload):
        return payload

    nested_content = payload.content.strip()
    if not nested_content.startswith('{'):
        return payload
    try:
        inner = extract_protocol_payload(nested_content)
    except ProtocolError:
        return payload
    if inner is None:
        return payload
    if isinstance(inner, FinalPayload):
        return _unwrap_nested_final(inner)
    return payload


def extract_protocol_payload(content: str) -> FinalPayload | ToolCallsPayload | None:
    """从可能混有解释文本的输出中抽取合法协议 JSON。"""
    decoder = json.JSONDecoder()
    first_protocol_error: ProtocolError | None = None
    for index, char in enumerate(content):
        if char != '{':
            continue
        try:
            obj, _ = decoder.raw_decode(content[index:])
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict) or 'type' not in obj:
            continue
        try:
            return validate_protocol_object(obj)
        except ProtocolError as exc:
            if first_protocol_error is None:
                first_protocol_error = exc
            continue
    if first_protocol_error is not None:
        raise first_protocol_error
    return None


def _looks_like_protocol(content: str) -> bool:
    cleaned = content.lstrip()
    if not (cleaned.startswith('{') or cleaned.startswith('```')):
        return False
    return '"type"' in cleaned or "'type'" in cleaned


def validate_protocol_object(obj: dict[str, object]) -> FinalPayload | ToolCallsPayload:
    payload_type = obj.get('type')
    if payload_type == 'final':
        content = obj.get('content')
        if not isinstance(content, str) or not content.strip():
            raise ProtocolError('final.content 必须是非空字符串。')
        return FinalPayload(content=content.strip())

    if payload_type == 'tool_call':
        return ToolCallsPayload(calls=[validate_tool_call(obj)])

    if payload_type == 'tool_calls':
        raw_calls = obj.get('calls')
        if not isinstance(raw_calls, list) or not raw_calls:
            raise ProtocolError('tool_calls.calls 必须是非空列表。')
        if len(raw_calls) > 5:
            raise ProtocolError('单轮最多允许 5 个 tool calls。')
        calls = [validate_tool_call(item) for item in raw_calls if isinstance(item, dict)]
        if len(calls) != len(raw_calls):
            raise ProtocolError('存在非法的 tool call 项。')
        return ToolCallsPayload(calls=calls)

    raise ProtocolError(f'未知协议类型: {payload_type}')


def validate_tool_call(obj: dict[str, object]) -> ToolCall:
    tool = obj.get('tool')
    args = obj.get('args', {})
    if not isinstance(tool, str) or not tool.strip():
        raise ProtocolError('tool 必须是非空字符串。')
    if not isinstance(args, dict):
        raise ProtocolError('args 必须是对象。')
    return ToolCall(tool=tool.strip(), args=args)


def build_tool_results_message(results: list[dict[str, object]]) -> str:
    payload = {
        'type': 'tool_results',
        'results': results,
    }
    return json.dumps(payload, ensure_ascii=False)
