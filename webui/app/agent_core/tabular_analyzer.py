# -*- coding: utf-8 -*-
"""新数据表格泛化处理引擎（拓展功能：支持用户上传 CSV/TSV 负荷表并自动分析出建议）。

原则：
- 所有统计量（峰谷负荷、峰值时刻、负荷率、日内均值、工作日/周末对比、异常尖峰、
  温度-负荷相关系数）全部由 Pandas/NumPy 确定性计算，不交由 LLM 估算。
- 输出统一的 DataProvenance(data_type='uploaded') 与 ECharts 图表描述。
"""

from __future__ import annotations

from collections import OrderedDict
import io
import os
import re
import threading
import uuid

import numpy as np
import pandas as pd

from .data_contract import make_uploaded_provenance


MAX_STORED_TABLES = 20
MAX_TABLE_BYTES = 5 * 1024 * 1024  # 5 MB

_TIME_COL_CANDIDATES = ('datetime', 'timestamp', 'time', 'date', 'ds', '时间', '日期', '时刻')
_LOAD_COL_CANDIDATES = ('nat_demand', 'load', 'demand', 'power', 'mw', 'kw', 'kwh', '负荷', '用电', '电量', '功率', 'y')
_TEMP_COL_CANDIDATES = ('temp', 'temperature', 't2m', '气温', '温度')


class TableAnalyzerError(ValueError):
    """表格解析或读取失败。"""


class _TableStore:
    def __init__(self, max_items: int = MAX_STORED_TABLES):
        self._lock = threading.Lock()
        self._items: OrderedDict[str, dict[str, object]] = OrderedDict()
        self._max_items = max_items

    def put(self, table_id: str, record: dict[str, object]) -> None:
        with self._lock:
            if table_id in self._items:
                self._items.move_to_end(table_id)
            self._items[table_id] = record
            while len(self._items) > self._max_items:
                self._items.popitem(last=False)

    def get(self, table_id: str) -> dict[str, object] | None:
        with self._lock:
            item = self._items.get(table_id)
            if item is not None:
                self._items.move_to_end(table_id)
            return item


_STORE = _TableStore()


def _decode_csv_text(raw_bytes: bytes) -> str:
    for enc in ('utf-8-sig', 'utf-8', 'gb18030', 'latin1'):
        try:
            return raw_bytes.decode(enc)
        except UnicodeDecodeError:
            continue
    raise TableAnalyzerError('无法识别文本编码，请使用 UTF-8 或 GB18030 编码导出 CSV。')


def _read_dataframe(filename: str, raw_bytes: bytes) -> pd.DataFrame:
    if len(raw_bytes) > MAX_TABLE_BYTES:
        raise TableAnalyzerError('上传文件超过 5 MB 上限，请截取典型时间段（如近 1–3 个月）后重试。')
    ext = os.path.splitext(filename.lower())[1]
    if ext in ('.xlsx', '.xls'):
        try:
            return pd.read_excel(io.BytesIO(raw_bytes))
        except ImportError as exc:
            raise TableAnalyzerError('当前环境未安装 openpyxl，请将 Excel 另存为 CSV 后再上传。') from exc
        except Exception as exc:
            raise TableAnalyzerError(f'Excel 解析失败：{exc}') from exc

    text = _decode_csv_text(raw_bytes)
    sep = '\t' if ext == '.tsv' else None
    try:
        df = pd.read_csv(io.StringIO(text), sep=sep, engine='python')
    except Exception as exc:
        raise TableAnalyzerError(f'CSV 解析失败：{exc}') from exc
    if df.empty or len(df.columns) < 1:
        raise TableAnalyzerError('上传表格为空或缺少有效列。')
    return df


def _pick_column(columns: list[str], candidates: tuple[str, ...]) -> str | None:
    lowered = {col: str(col).strip().lower() for col in columns}
    for cand in candidates:
        for col, low in lowered.items():
            if low == cand:
                return col
    for cand in candidates:
        for col, low in lowered.items():
            if cand in low:
                return col
    return None


def _infer_unit(load_col: str) -> str:
    low = load_col.lower()
    if 'kwh' in low:
        return 'kWh'
    if 'mwh' in low:
        return 'MWh'
    if 'kw' in low:
        return 'kW'
    if 'mw' in low or 'demand' in low or '负荷' in low:
        return 'MW'
    return '数值单位'


def _detect_schema(df: pd.DataFrame) -> tuple[str | None, str, str | None, str]:
    cols = [str(c) for c in df.columns]
    time_col = _pick_column(cols, _TIME_COL_CANDIDATES)
    if time_col is None:
        # 尝试首列能否解析为日期时间
        first_col = cols[0]
        parsed = pd.to_datetime(df[first_col].head(20), errors='coerce')
        if parsed.notna().mean() >= 0.8:
            time_col = first_col

    numeric_cols: list[str] = []
    for col in cols:
        if col == time_col:
            continue
        series = pd.to_numeric(df[col], errors='coerce')
        if series.notna().mean() >= 0.6:
            numeric_cols.append(col)

    if not numeric_cols:
        raise TableAnalyzerError('未在表格中识别到有效数值负荷列，请至少包含一列负荷/用电数值。')

    load_col = _pick_column(numeric_cols, _LOAD_COL_CANDIDATES) or numeric_cols[0]
    temp_candidates = [c for c in numeric_cols if c != load_col]
    temp_col = _pick_column(temp_candidates, _TEMP_COL_CANDIDATES)
    unit = _infer_unit(load_col)
    return time_col, load_col, temp_col, unit


def ingest_table_bytes(filename: str, raw_bytes: bytes) -> dict[str, object]:
    """解析上传的负荷表格并注册到内存分析库，返回 table_id 与字段映射。"""
    clean_name = os.path.basename(str(filename or 'uploaded.csv').strip()) or 'uploaded.csv'
    df = _read_dataframe(clean_name, raw_bytes)
    time_col, load_col, temp_col, unit = _detect_schema(df)

    table_id = f'tbl-{uuid.uuid4().hex[:10]}'
    _STORE.put(table_id, {
        'table_id': table_id,
        'filename': clean_name,
        'df': df,
        'time_col': time_col,
        'load_col': load_col,
        'temp_col': temp_col,
        'unit': unit,
    })

    preview_rows = df.head(3).fillna('').astype(str).to_dict(orient='records')
    return {
        'table_id': table_id,
        'filename': clean_name,
        'rows': int(len(df)),
        'columns': [str(c) for c in df.columns],
        'detected': {
            'time_col': time_col or '无（按行序号分析）',
            'load_col': load_col,
            'temp_col': temp_col or '无',
            'unit': unit,
        },
        'preview': preview_rows,
    }


def analyze_table(table_id: str, question: str = '') -> dict[str, object]:
    """对已上传表格做确定性统计分析、日内峰谷识别、异常尖峰检测与削峰建议生成。"""
    record = _STORE.get(str(table_id or '').strip())
    if record is None:
        raise TableAnalyzerError('未找到对应上传表格（可能已过期或服务已重启），请重新上传 CSV 表格。')

    df_raw: pd.DataFrame = record['df']  # type: ignore[assignment]
    filename = str(record['filename'])
    time_col = record['time_col']
    load_col = str(record['load_col'])
    temp_col = record['temp_col']
    unit = str(record['unit'])

    work = df_raw.copy()
    work['_load'] = pd.to_numeric(work[load_col], errors='coerce')
    valid_mask = work['_load'].notna()
    missing_count = int((~valid_mask).sum())
    work = work[valid_mask].copy()
    if work.empty:
        raise TableAnalyzerError(f'负荷列 {load_col} 全部为空或非数值。')

    has_time = False
    if time_col:
        work['_dt'] = pd.to_datetime(work[time_col], errors='coerce')
        if work['_dt'].notna().mean() >= 0.7:
            work = work[work['_dt'].notna()].sort_values('_dt').reset_index(drop=True)
            has_time = True

    vals = work['_load'].to_numpy(dtype=float)
    mean_v = float(np.mean(vals))
    std_v = float(np.std(vals))
    max_i = int(np.argmax(vals))
    min_i = int(np.argmin(vals))
    max_v = float(vals[max_i])
    min_v = float(vals[min_i])
    load_factor = (mean_v / max_v * 100.0) if max_v > 0 else 0.0
    peak_valley_diff = max_v - min_v
    peak_valley_ratio = (max_v / min_v) if min_v > 1e-6 else float('nan')

    if has_time:
        labels = [ts.strftime('%Y-%m-%d %H:%M') for ts in work['_dt']]
        time_scope = f'{labels[0]} ~ {labels[-1]}（共 {len(work)} 条有效记录）'
        peak_label = labels[max_i]
        valley_label = labels[min_i]
    else:
        labels = [f'#{i + 1}' for i in range(len(work))]
        time_scope = f'行序 #1 ~ #{len(work)}（共 {len(work)} 条记录，未提供时间列）'
        peak_label = labels[max_i]
        valley_label = labels[min_i]

    # 异常尖峰（z-score > 2.2）
    spikes: list[dict[str, object]] = []
    if std_v > 1e-6:
        z_scores = (vals - mean_v) / std_v
        spike_idx = np.where(z_scores > 2.2)[0]
        ranked = sorted(spike_idx, key=lambda i: float(vals[i]), reverse=True)[:5]
        for idx in ranked:
            spikes.append({
                'time': labels[int(idx)],
                'value': round(float(vals[int(idx)]), 2),
                'z_score': round(float(z_scores[int(idx)]), 2),
            })

    # 24h 日内均值与工作日/周末对比
    hourly_chart = None
    weekday_mean = weekend_mean = None
    peak_hours_text = ''
    if has_time:
        work['_hour'] = work['_dt'].dt.hour
        hourly = work.groupby('_hour')['_load'].mean().reindex(range(24))
        valid_hours = hourly.dropna()
        if len(valid_hours) >= 4:
            top_h = int(valid_hours.idxmax())
            low_h = int(valid_hours.idxmin())
            peak_hours_text = f'{top_h:02d}:00（均值 {float(valid_hours.loc[top_h]):.1f} {unit}），低谷时段约 {low_h:02d}:00（均值 {float(valid_hours.loc[low_h]):.1f} {unit}）'
            hourly_chart = {
                'id': f'{table_id}-hourly',
                'title': f'{filename} · 24 小时日内平均负荷剖面（{unit}）',
                'badge': '用户表格',
                'badge_type': 'uploaded',
                'chart_type': 'bar',
                'x': [f'{h:02d}时' for h in range(24)],
                'y_name': unit,
                'series': [{
                    'name': f'日内均值 ({load_col})',
                    'type': 'bar',
                    'color': '#c00000',
                    'data': [None if pd.isna(v) else round(float(v), 2) for v in hourly.tolist()],
                }],
            }
        is_we = work['_dt'].dt.dayofweek >= 5
        if is_we.any() and (~is_we).any():
            weekday_mean = float(work.loc[~is_we, '_load'].mean())
            weekend_mean = float(work.loc[is_we, '_load'].mean())

    # 温度相关性
    temp_corr = None
    if temp_col:
        temp_vals = pd.to_numeric(work[temp_col], errors='coerce').to_numpy(dtype=float)
        mask_t = ~np.isnan(temp_vals)
        if mask_t.sum() >= 10 and np.std(temp_vals[mask_t]) > 1e-6 and np.std(vals[mask_t]) > 1e-6:
            temp_corr = float(np.corrcoef(vals[mask_t], temp_vals[mask_t])[0, 1])

    # 采样代表性时序曲线（最多 168 点）
    step = max(1, len(work) // 168)
    sampled_idx = list(range(0, len(work), step))[:168]
    series_chart = {
        'id': f'{table_id}-series',
        'title': f'{filename} · 负荷时序采样趋势（{unit}）',
        'badge': '用户表格',
        'badge_type': 'uploaded',
        'chart_type': 'line',
        'x': [labels[i] for i in sampled_idx],
        'y_name': unit,
        'series': [{
            'name': load_col,
            'type': 'line',
            'color': '#2d2526',
            'data': [round(float(vals[i]), 2) for i in sampled_idx],
        }],
    }

    # 生成可执行调度与节能建议
    suggestions: list[str] = []
    if load_factor < 72.0:
        suggestions.append(
            f'负荷率偏低（{load_factor:.1f}%，峰谷差 {peak_valley_diff:.1f} {unit}），峰谷波动显著；建议在高峰时段（{peak_hours_text or peak_label}）推行错峰生产或配置削峰储能。'
        )
    else:
        suggestions.append(
            f'整体负荷率较高（{load_factor:.1f}%），基荷平稳；可针对峰值时刻（{peak_label}）周边 2 小时实施短时需求响应。'
        )
    if temp_corr is not None:
        if temp_corr >= 0.45:
            suggestions.append(
                f'负荷与温度呈较强正相关（r={temp_corr:.3f}），温控/制冷占比突出；建议在高温高峰前 1 小时进行建筑预冷，并在高峰期间小幅上调制冷设定阈值（+1°C~+2°C）。'
            )
        elif temp_corr <= -0.45:
            suggestions.append(
                f'负荷与温度呈明显负相关（r={temp_corr:.3f}），采暖/制热负荷特征显著；建议结合蓄热或分时热泵调控平抑低温尖峰。'
            )
        else:
            suggestions.append(f'温度与负荷线性相关性中等偏弱（r={temp_corr:.3f}），说明非温控生产/刚性基荷占比较大，需优先排摸非温控时段排班。')
    if spikes:
        suggestions.append(
            f'检测到 {len(spikes)} 个显著高负荷尖峰（最高 {spikes[0]["value"]} {unit} @ {spikes[0]["time"]}），建议核查是否对应集中启机或极端天气事件，必要时设置需量电费预警线。'
        )
    if weekday_mean is not None and weekend_mean is not None:
        diff_wd = weekday_mean - weekend_mean
        suggestions.append(
            f'工作日均值 {weekday_mean:.1f} {unit} vs 周末均值 {weekend_mean:.1f} {unit}（差值 {diff_wd:+.1f} {unit}），可对工作日与周末实施差异化分时调度策略。'
        )

    provenance = make_uploaded_provenance(filename, time_scope, unit).to_dict()
    evidence = {
        '文件名': filename,
        '负荷列/单位': f'{load_col}（{unit}）',
        '记录跨度': time_scope,
        '平均值': f'{mean_v:.2f} {unit}',
        '峰值(时刻)': f'{max_v:.2f} {unit}（{peak_label}）',
        '谷值(时刻)': f'{min_v:.2f} {unit}（{valley_label}）',
        '峰谷差/负荷率': f'{peak_valley_diff:.2f} {unit} / {load_factor:.1f}%',
    }
    if temp_corr is not None:
        evidence['温度相关性 r'] = f'{temp_corr:.3f}'
    if spikes:
        evidence['异常尖峰数'] = f'{len(spikes)} 个（z > 2.2）'

    out_lines = [
        f'[数据口径: 用户表格 uploaded] 文件={filename} | 负荷列={load_col} ({unit}) | 有效记录={len(work)}（缺失 {missing_count}）',
        f'统计概览: 均值 {mean_v:.2f} {unit} | 最大值 {max_v:.2f} {unit}（{peak_label}）| 最小值 {min_v:.2f} {unit}（{valley_label}）| 峰谷差 {peak_valley_diff:.2f} {unit}（峰谷比 {peak_valley_ratio:.2f}x）| 负荷率 {load_factor:.1f}%',
    ]
    if peak_hours_text:
        out_lines.append(f'日内规律: 高峰均值出现在 {peak_hours_text}')
    if weekday_mean is not None and weekend_mean is not None:
        out_lines.append(f'周内对比: 工作日均值 {weekday_mean:.2f} {unit} vs 周末均值 {weekend_mean:.2f} {unit}（差值 {weekday_mean - weekend_mean:+.2f} {unit}）')
    if temp_corr is not None:
        out_lines.append(f'气象敏感性: {temp_col} 与 {load_col} 皮尔逊相关系数 r = {temp_corr:.4f}')
    if spikes:
        out_lines.append('异常尖峰 Top: ' + '；'.join(f"{s['time']}={s['value']} {unit} (z={s['z_score']})" for s in spikes))
    out_lines.append('程序化调度建议:')
    for idx, sg in enumerate(suggestions, start=1):
        out_lines.append(f'{idx}. {sg}')

    charts = [c for c in (hourly_chart, series_chart) if c is not None]
    return {
        'output': '\n'.join(out_lines),
        'summary': (
            f'已完成上传表格【{filename}】分析：均值 {mean_v:.1f} {unit}、峰值 {max_v:.1f} {unit}（{peak_label}）、'
            f'负荷率 {load_factor:.1f}%，已生成 {len(suggestions)} 条调度建议。'
        ),
        'evidence': evidence,
        'boundary': provenance['caveat'],
        'provenance': provenance,
        'charts': charts,
        'suggestions': suggestions,
        'question': question,
    }
