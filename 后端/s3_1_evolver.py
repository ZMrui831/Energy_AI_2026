# -*- coding: utf-8 -*-
"""
S3-1: 孪生演化调度器 Evolver
宏观因子（世行 GDP/人口/产业结构 + COVID 冲击）→ 孪生参数时间序列
参数：总人口、人群比例、空调渗透率（Bass 扩散）、作息 shift（低敏感，固定）
输出：按时间索引的参数序列，供 DigitalTwinEngine 演化模式使用。
对现有引擎侵入最小：不传演化参数时行为与旧引擎完全一致（回归保证）。
"""
from __future__ import annotations
import numpy as np
import pandas as pd

COHORT_ORDER = ['上班族', '学生', '老年人', '居家办公', '商业服务', '工业人口']


def softmax(x):
    e = np.exp(np.asarray(x, dtype=float) - np.max(x))
    return e / e.sum()


class Evolver:
    """宏观因子 → 孪生参数演化。

    演化规则（参数来源可审计，见 data/macro_panama.csv）：
    - 总人口：以 2015 年基准人口为 1，乘数 = N(y)/N(2015)，全国人口增长率传导到典型人口剖面
    - 人群比例：基础比例随产业结构与 COVID 冲击调整后 softmax 归一化
        * 居家办公：0.08 × (1 + 2.5×covid) + 0.003×年序  （COVID 冲击 3.5 倍，年趋势 +0.003）
        * 上班族：  0.31 × (1 - 0.25×covid)
        * 商业服务：0.16 × (服务业占比 / 2015 基准 66.65)
        * 工业人口：0.12 × (工业占比 / 2015 基准 26.58)
        * 学生 0.18、老年人 0.15 固定（学期结构、老龄化短期稳定）
    - 空调渗透率：Bass 扩散 p(t) = p_max / (1 + exp(-k(t - t0)))，k=0.4，t0=2016，
        2015 年约 0.34，2020 年约 0.71，随人均收入上升
    - 制冷阈值：预留 brent 油价通道，油价列缺失时固定 26°C（标注）
    - 作息 shift：固定 2h（低敏感，标注参数）
    """

    def __init__(self, macro_csv: str, base_population: float = 550_000,
                 base_ratios: dict | None = None, ac_max: float = 0.85):
        self.macro = pd.read_csv(macro_csv)
        self.macro = self.macro.sort_values('year').reset_index(drop=True)
        self.base_population = base_population
        self.base_ratios = dict(base_ratios) if base_ratios else {
            '上班族': 0.31, '学生': 0.18, '老年人': 0.15,
            '居家办公': 0.08, '商业服务': 0.16, '工业人口': 0.12,
        }
        self.ac_max = ac_max
        self._year_params = self._build_year_params()

    def _build_year_params(self) -> dict:
        out = {}
        base_pop_y0 = float(self.macro.iloc[0]['pop'])
        base_service = 66.652155427
        base_industry = 26.5789491044727
        for _, row in self.macro.iterrows():
            y = int(row['year'])
            covid = float(row.get('covid_dummy', 0) or 0)
            pop_mult = float(row['pop']) / base_pop_y0
            service_ratio = float(row.get('service_pct') or base_service) / base_service
            industry_ratio = float(row.get('industry_pct') or base_industry) / base_industry
            year_idx = y - 2015
            ratios = dict(self.base_ratios)
            ratios['居家办公'] = self.base_ratios['居家办公'] * (1 + 2.5 * covid) + 0.003 * year_idx
            ratios['上班族'] = self.base_ratios['上班族'] * (1 - 0.25 * covid)
            ratios['商业服务'] = self.base_ratios['商业服务'] * service_ratio
            ratios['工业人口'] = self.base_ratios['工业人口'] * industry_ratio
            norm = softmax([ratios[c] for c in COHORT_ORDER])
            ratios = {c: float(v) for c, v in zip(COHORT_ORDER, norm)}
            ac_pen = self.ac_max / (1 + np.exp(-0.4 * (y - 2016)))
            out[y] = {'pop_mult': float(pop_mult), 'ratios': ratios, 'ac_pen': float(ac_pen)}
        return out

    def params_at_year(self, year: int) -> dict:
        if year in self._year_params:
            return self._year_params[year]
        ys = sorted(self._year_params)
        lo = max(y for y in ys if y <= year)
        hi = min(y for y in ys if y >= year)
        if lo == hi:
            return self._year_params[lo]
        a, b = self._year_params[lo], self._year_params[hi]
        f = (year - lo) / (hi - lo)
        return {
            'pop_mult': a['pop_mult'] + (b['pop_mult'] - a['pop_mult']) * f,
            'ratios': {c: a['ratios'][c] + (b['ratios'][c] - a['ratios'][c]) * f for c in COHORT_ORDER},
            'ac_pen': a['ac_pen'] + (b['ac_pen'] - a['ac_pen']) * f,
        }

    def param_series(self, datetimes: pd.DatetimeIndex) -> dict:
        years = np.array([ts.year for ts in datetimes], dtype=float)
        frac = np.array([(ts.month - 1) / 12.0 for ts in datetimes], dtype=float)
        yearf = years + frac
        n = len(yearf)
        pop_mult = np.zeros(n)
        ac_pen = np.zeros(n)
        ratio_mat = np.zeros((n, len(COHORT_ORDER)))
        y0 = yearf[0]
        for i, yf in enumerate(yearf):
            p = self.params_at_year(int(np.floor(yf)))
            pop_mult[i] = p['pop_mult']
            ac_pen[i] = p['ac_pen']
            ratio_mat[i] = [p['ratios'][c] for c in COHORT_ORDER]
        return {
            'total_population': self.base_population * pop_mult,
            'cohort_ratios': ratio_mat,
            'ac_max_penetration': ac_pen,
            'hour_shift': np.full(n, 2.0),
            'years': yearf,
        }
