# -*- coding: utf-8 -*-
"""小模型与 Agent 共用的确定性参数解析。

这里只把用户明确表达转换成受控工具参数，不推测缺失的业务数字。
"""
from __future__ import annotations

import re


BASE_AC_TEMPERATURE = 26.0
MIN_DELTA = -3.0
MAX_DELTA = 4.0
MAX_FORECAST_HOURS = 168

_CN_DIGITS = {
    '零': 0, '〇': 0, '一': 1, '二': 2, '两': 2, '三': 3, '四': 4,
    '五': 5, '六': 6, '七': 7, '八': 8, '九': 9,
}
_NUMBER_TOKEN = r'(?:\d+(?:\.\d+)?|[零〇一二两三四五六七八九十点半]+)'


def parse_number(value: str) -> float | None:
    token = str(value or '').strip()
    if not token:
        return None
    try:
        return float(token)
    except ValueError:
        pass
    if token == '半':
        return 0.5
    if token.endswith('半') and token[:-1] in _CN_DIGITS:
        return _CN_DIGITS[token[:-1]] + 0.5
    if '点' in token:
        integer, fraction = token.split('点', 1)
        left = parse_number(integer or '零')
        if left is None or not fraction or any(char not in _CN_DIGITS for char in fraction):
            return None
        digits = ''.join(str(_CN_DIGITS[char]) for char in fraction)
        return left + int(digits) / (10 ** len(digits))
    if '十' in token:
        left, right = token.split('十', 1)
        tens = _CN_DIGITS.get(left, 1) if left else 1
        ones = _CN_DIGITS.get(right, 0) if right else 0
        if (left and left not in _CN_DIGITS) or (right and right not in _CN_DIGITS):
            return None
        return float(tens * 10 + ones)
    if all(char in _CN_DIGITS for char in token):
        if len(token) == 1:
            return float(_CN_DIGITS[token])
        return float(''.join(str(_CN_DIGITS[char]) for char in token))
    return None


def _normalize(text: str) -> str:
    return str(text or '').lower().replace('℃', '°c').replace('摄氏度', '度')


def parse_temperature_action(text: str, base: float = BASE_AC_TEMPERATURE) -> dict:
    """返回 mode=delta/shutdown/unknown，delta 始终相对 26°C 基准。"""
    value = _normalize(text)
    shutdown_terms = ('全关', '关闭空调', '关闭全部空调', '关闭所有空调', '空调关闭',
                      '全部关闭', '都关', '全停', '不开空调', '不开冷气')
    shutdown_pattern = re.search(r'(?:关闭|停用).{0,5}(?:全部|所有)?.{0,3}(?:空调|冷气)', value)
    if any(term in value for term in shutdown_terms) or shutdown_pattern:
        return {'mode': 'shutdown', 'delta': None, 'target': None, 'error': None}

    # 绝对设定温度：“调到28度”、“开到二十四度”。
    absolute = re.search(
        rf'(?:设(?:置)?|调|开|改)(?:到|至|为)\s*({_NUMBER_TOKEN})\s*(?:度|°?c)', value)
    if absolute:
        target = parse_number(absolute.group(1))
        if target is not None:
            delta = round(target - base, 6)
            if not MIN_DELTA <= delta <= MAX_DELTA:
                return {
                    'mode': 'delta', 'delta': delta, 'target': target,
                    'error': (f'目标温度超出系统支持范围 {base + MIN_DELTA:g}°C–{base + MAX_DELTA:g}°C，'
                              f'本次不执行模拟。请确认制冷还是制热、目标温度还是相对变化量，以及模拟窗口；'
                              f'基准温度为 {base:g}°C，可调整 {MIN_DELTA:+g}°C–{MAX_DELTA:+g}°C。'),
                }
            return {'mode': 'delta', 'delta': delta, 'target': target, 'error': None}

    signed = re.search(rf'([+-])\s*({_NUMBER_TOKEN})\s*(?:度|°?c)', value)
    if signed:
        number = parse_number(signed.group(2))
        if number is not None:
            delta = number if signed.group(1) == '+' else -number
            error = None if MIN_DELTA <= delta <= MAX_DELTA else (
                f'阈值变化超出可计算范围 {MIN_DELTA:+g}°C–{MAX_DELTA:+g}°C，本次不执行模拟。')
            return {'mode': 'delta', 'delta': delta, 'target': base + delta, 'error': error}

    directions = (
        (1, ('调高', '上调', '提高', '升高', '增加', '开高', '调大')),
        (-1, ('调低', '下调', '降低', '减少', '开低', '调小')),
    )
    for sign, words in directions:
        joined = '|'.join(map(re.escape, words))
        patterns = (
            rf'(?:{joined})(?:到|至)?\s*({_NUMBER_TOKEN})\s*(?:度|°?c)',
            rf'({_NUMBER_TOKEN})\s*(?:度|°?c).*?(?:{joined})',
        )
        for pattern in patterns:
            found = re.search(pattern, value)
            if found:
                number = parse_number(found.group(1))
                if number is None:
                    continue
                delta = sign * number
                error = None if MIN_DELTA <= delta <= MAX_DELTA else (
                    f'阈值变化超出可计算范围 {MIN_DELTA:+g}°C–{MAX_DELTA:+g}°C，本次不执行模拟。')
                return {'mode': 'delta', 'delta': delta, 'target': base + delta, 'error': error}

    action_words = ('调高', '调低', '上调', '下调', '开高', '开低', '调大', '调小', '阈值', '设定温度')
    if any(word in value for word in action_words):
        return {
            'mode': 'unknown', 'delta': None, 'target': None,
            'error': '请明确空调阈值的调整幅度或目标温度，例如“调高一度”或“设为 28°C”。',
        }
    return {'mode': 'unknown', 'delta': None, 'target': None, 'error': None}


def parse_forecast_horizon(text: str, default: int = 24,
                           maximum: int = MAX_FORECAST_HOURS) -> dict:
    value = _normalize(text)
    hours = default
    explicit = False
    found = re.search(rf'({_NUMBER_TOKEN})\s*(小时|h\b|天|日|周|星期|个月|月|年)', value)
    if found:
        number = parse_number(found.group(1))
        unit = found.group(2)
        if number is not None:
            explicit = True
            multiplier = 1 if unit in ('小时', 'h') else (24 if unit in ('天', '日') else (
                168 if unit in ('周', '星期') else (24 * 30 if unit in ('个月', '月') else 24 * 365)))
            hours = int(number * multiplier)
    elif '后天' in value:
        hours, explicit = 48, True
    elif '明天' in value:
        hours, explicit = 24, True
    elif '下周' in value:
        hours, explicit = 168, True

    if hours < 1 or hours > maximum:
        return {
            'hours': hours, 'explicit': explicit,
            'error': f'系统仅支持数据集末端后 1–{maximum} 小时的外推；请将预测范围调整到 7 天以内。',
        }
    return {'hours': hours, 'explicit': explicit, 'error': None}
