# -*- coding: utf-8 -*-
"""负荷变化期补充实验历史回放只读数据源（2020-03-26 至 2020-05-12，48 天 / 1,152 小时）。"""
from __future__ import annotations

import csv
from functools import lru_cache
import json
import os
import re

from .config import (
    CQR_2019H2_COMPARISON_PATH,
    PROJECT_FACTS,
    REPLAY_DAILY_PATH,
    REPLAY_HOURLY_PATH,
    REPLAY_SUMMARY_PATH,
)

REPLAY_MIN_DATE = '2020-03-26'
REPLAY_MAX_DATE = '2020-05-12'

_PRESET_RANGES = {
    'all': (REPLAY_MIN_DATE, REPLAY_MAX_DATE, '全部 48 天（2020-03-26 至 2020-05-12）'),
    'peak': ('2020-04-16', '2020-04-17', 'PPT 峰值示例（2020-04-16 至 2020-04-17）'),
    'reserve': ('2020-05-05', '2020-05-05', 'PPT 逐时备用示例（2020-05-05）'),
}

_NUMERIC_HOURLY_FIELDS = (
    'actual_mw',
    'no_twin_mw',
    'service_twin_mw',
    'peak20_mw',
    'correction_mw',
    'q10_raw_mw',
    'q50_raw_mw',
    'q90_raw_mw',
    'q90_shift_mw',
    'calibrated_upper_mw',
    'central_lower_mw',
    'central_upper_mw',
    'uniform_reserve_mw',
    'interval_reserve_mw',
    'A_supply_mw',
    'A_gap_mw',
    'B_supply_mw',
    'B_gap_mw',
    'C_supply_mw',
    'C_gap_mw',
)


@lru_cache(maxsize=1)
def _load_cqr_2019h2() -> dict:
    fallback = {
        'coverage_pct': 87.27,
        'mean_width_mw': 53.47,
        'raw_coverage_pct': 77.85,
        'window': '2019H2',
    }
    if not os.path.isfile(CQR_2019H2_COMPARISON_PATH):
        return fallback
    with open(CQR_2019H2_COMPARISON_PATH, encoding='utf-8-sig', newline='') as source:
        rows = list(csv.DictReader(source))
    norm_cqr = next((r for r in rows if 'normalized CQR' in r.get('method', '')), None)
    raw_q = next((r for r in rows if 'raw q10-q90' in r.get('method', '')), None)
    return {
        'coverage_pct': round(float(norm_cqr['coverage_pct']), 2) if norm_cqr else fallback['coverage_pct'],
        'mean_width_mw': round(float(norm_cqr['mean_width_mw']), 2) if norm_cqr else fallback['mean_width_mw'],
        'raw_coverage_pct': round(float(raw_q['coverage_pct']), 2) if raw_q else fallback['raw_coverage_pct'],
        'window': '2019H2',
    }


@lru_cache(maxsize=1)
def _load_summary_file() -> dict:
    if os.path.isfile(REPLAY_SUMMARY_PATH):
        with open(REPLAY_SUMMARY_PATH, encoding='utf-8') as source:
            data = json.load(source)
    else:
        sup = PROJECT_FACTS['supplementary_replay']
        data = {
            'id': 'panama_load_change_replay_2020',
            'label': '负荷变化期历史回放',
            'menu_default_enabled': False,
            'start': '2020-03-26 00:00:00',
            'end_inclusive': '2020-05-12 23:00:00',
            'n_hours': sup['n_hours'],
            'n_days': sup['n_days'],
            'clock': '源数据巴拿马本地钟点，无时区后缀，前端保留原钟点',
            'point_metrics': sup['point_metrics'],
            'interval_coverage': sup['interval_coverage'],
            'reserve_replay': {
                'strategies': {
                    'A': {'label': '无孪生点预测＋均匀备用', **sup['reserve_replay']['A']},
                    'B': {'label': '孪生与峰值校正＋均匀备用', **sup['reserve_replay']['B']},
                    'C': {'label': '同一校正点预测＋区间逐时备用', **sup['reserve_replay']['C']},
                },
                'shared_budget_mw_h': sup['reserve_replay']['shared_budget_mw_h'],
                'b_to_c_gap_reduction_pct': sup['reserve_replay']['b_to_c_gap_reduction_pct'],
                'b_to_c_extra_covered_hours': sup['reserve_replay']['b_to_c_extra_covered_hours'],
                'cap_mw': sup['reserve_replay']['cap_mw'],
                'scope': sup['scope'],
            },
            'ppt_examples': {'peak': ['2020-04-16', '2020-04-17'], 'reserve': ['2020-05-05']},
        }
    return data


def get_replay_summary() -> dict:
    """返回 48 天变化期回放与 2019H2 独立 CQR 汇总指标（只读深拷贝）。"""
    summary = json.loads(json.dumps(_load_summary_file(), ensure_ascii=False))
    summary['cqr_2019h2'] = dict(_load_cqr_2019h2())
    return summary


@lru_cache(maxsize=1)
def _load_hourly_rows() -> tuple[dict, ...]:
    if not os.path.isfile(REPLAY_HOURLY_PATH):
        raise FileNotFoundError(f'缺少回放逐时文件: {REPLAY_HOURLY_PATH}')
    rows = []
    with open(REPLAY_HOURLY_PATH, encoding='utf-8-sig', newline='') as source:
        for raw in csv.DictReader(source):
            item = {'datetime': raw['datetime']}
            for field in _NUMERIC_HOURLY_FIELDS:
                item[field] = round(float(raw[field]), 2)
            rows.append(item)
    return tuple(rows)


@lru_cache(maxsize=1)
def _load_daily_rows() -> tuple[dict, ...]:
    if not os.path.isfile(REPLAY_DAILY_PATH):
        raise FileNotFoundError(f'缺少回放逐日文件: {REPLAY_DAILY_PATH}')
    rows = []
    with open(REPLAY_DAILY_PATH, encoding='utf-8-sig', newline='') as source:
        for raw in csv.DictReader(source):
            rows.append({
                'date': raw['date'],
                'shared_budget_mw_h': round(float(raw['shared_budget_mw_h']), 2),
                'A_gap_mwh': round(float(raw['A_gap_mwh']), 2),
                'B_gap_mwh': round(float(raw['B_gap_mwh']), 2),
                'C_gap_mwh': round(float(raw['C_gap_mwh']), 2),
            })
    return tuple(rows)


def _validate_date(value: str | None, label: str) -> str:
    text = str(value or '').strip()
    if not re.fullmatch(r'\d{4}-\d{2}-\d{2}', text):
        raise ValueError(f'{label} 必须为 YYYY-MM-DD 格式')
    if text < REPLAY_MIN_DATE or text > REPLAY_MAX_DATE:
        raise ValueError(f'{label} 须在 {REPLAY_MIN_DATE} 至 {REPLAY_MAX_DATE} 范围内')
    return text


def query_replay(preset: str = 'peak', start_date: str | None = None, end_date: str | None = None) -> dict:
    """按预设窗口或自定义日期范围查询 48 天变化期回放数据。"""
    if preset == 'custom':
        s_date = _validate_date(start_date, 'start_date')
        e_date = _validate_date(end_date or s_date, 'end_date')
        if s_date > e_date:
            raise ValueError('start_date 不能晚于 end_date')
        window_label = s_date if s_date == e_date else f'{s_date} 至 {e_date}'
    elif preset in _PRESET_RANGES:
        s_date, e_date, window_label = _PRESET_RANGES[preset]
    else:
        raise ValueError('preset 必须为 all / peak / reserve / custom')

    hourly = [row for row in _load_hourly_rows() if s_date <= row['datetime'][:10] <= e_date]
    daily_all = list(_load_daily_rows())
    daily_slice = [row for row in daily_all if s_date <= row['date'] <= e_date]
    if not hourly:
        raise ValueError('所选时间窗内无回放数据')

    summary = get_replay_summary()
    cqr = summary.pop('cqr_2019h2')
    window_stats = {
        'hours': len(hourly),
        'days': len(daily_slice),
        'actual_peak_mw': round(max(r['actual_mw'] for r in hourly), 2),
        'no_twin_peak_mw': round(max(r['no_twin_mw'] for r in hourly), 2),
        'service_twin_peak_mw': round(max(r['service_twin_mw'] for r in hourly), 2),
        'peak20_peak_mw': round(max(r['peak20_mw'] for r in hourly), 2),
        'b_gap_mwh': round(sum(r['B_gap_mw'] for r in hourly), 2),
        'c_gap_mwh': round(sum(r['C_gap_mw'] for r in hourly), 2),
        'b_gap_hours': sum(1 for r in hourly if r['B_gap_mw'] > 1e-6),
        'c_gap_hours': sum(1 for r in hourly if r['C_gap_mw'] > 1e-6),
        'shared_budget_mw_h': round(sum(r['shared_budget_mw_h'] for r in daily_slice), 2),
    }
    return {
        'summary': summary,
        'cqr_2019h2': cqr,
        'window': {
            'preset': preset,
            'start_date': s_date,
            'end_date': e_date,
            'label': window_label,
        },
        'window_stats': window_stats,
        'hourly': hourly,
        'daily': daily_all,
    }
