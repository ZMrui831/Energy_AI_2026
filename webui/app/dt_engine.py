# -*- coding: utf-8 -*-
"""
主动端数字孪生引擎 —— 从 notebook「五年数据.ipynb」Cell 13-15 忠实移植
6 类人群 × 行为状态机 × 9 类设备 × 天气 Sigmoid 调制
人口尺度参数仅用于演示性负荷分解，最终量级通过数据标定对齐。
"""
from __future__ import annotations
import numpy as np
import pandas as pd


class DTConfig:
    """数字孪生超参数（答辩可逐项解释来源）"""
    def __init__(self):
        self.total_population = 550_000            # 归一化演示人口尺度，不代表巴拿马真实人口
        self.cohort_ratios = {                     # 人群比例（按省产业结构校准）
            '上班族': 0.31, '学生': 0.18, '老年人': 0.15,
            '居家办公': 0.08, '商业服务': 0.16, '工业人口': 0.12,
        }
        # v3 演化端点是行为模型参数，不作为真实人口统计结论。
        self.cohort_ratios_2020 = {
            '上班族': 0.30, '学生': 0.18, '老年人': 0.15,
            '居家办公': 0.10, '商业服务': 0.17, '工业人口': 0.10,
        }
        self.device_power = {                      # 设备功率 W（能效标识/统计典型值）
            '照明': 15, '空调_制冷': 800, '空调_制热': 1200, '冰箱': 100,
            '烹饪': 500, '热水': 300, '电子设备': 50, '洗衣烘干': 400, '工业设备': 2000,
        }
        self.ac_cool_temp_threshold = 26           # 制冷启动温度
        self.ac_heat_temp_threshold = 18           # 制热启动温度
        self.ac_curve_steepness = 0.5              # S-curve 陡度
        self.ac_max_penetration = 0.85             # 空调最大普及率
        self.hour_shift = 2                        # 行为状态机的校准偏移，保持已验证模拟口径

    def cohort_ratios_for_year(self, year):
        """在 2015—2020 模型端点间线性插值，年份超界时夹紧。"""
        alpha = min(1.0, max(0.0, (float(year) - 2015.0) / 5.0))
        return {
            name: (1 - alpha) * ratio + alpha * self.cohort_ratios_2020[name]
            for name, ratio in self.cohort_ratios.items()
        }


class BehaviorStateMachine:
    """行为状态机：每个群体在 时间×星期×天气×学期 下的行为状态概率"""

    STATE_DEVICE_PROBS = {
        '睡眠':     {'照明': 0.05, '空调_制冷': 0.6, '空调_制热': 0.6, '冰箱': 1.0, '烹饪': 0.0, '热水': 0.0, '电子设备': 0.1,  '洗衣烘干': 0.0, '工业设备': 0.0},
        '外出工作': {'照明': 0.0,  '空调_制冷': 0.1, '空调_制热': 0.1, '冰箱': 1.0, '烹饪': 0.0, '热水': 0.0, '电子设备': 0.05, '洗衣烘干': 0.0, '工业设备': 0.0},
        '居家活动': {'照明': 0.3,  '空调_制冷': 0.4, '空调_制热': 0.4, '冰箱': 1.0, '烹饪': 0.1, '热水': 0.1, '电子设备': 0.5,  '洗衣烘干': 0.1, '工业设备': 0.0},
        '烹饪':     {'照明': 0.8,  '空调_制冷': 0.3, '空调_制热': 0.3, '冰箱': 1.0, '烹饪': 1.0, '热水': 0.3, '电子设备': 0.2,  '洗衣烘干': 0.0, '工业设备': 0.0},
        '休闲娱乐': {'照明': 0.6,  '空调_制冷': 0.5, '空调_制热': 0.5, '冰箱': 1.0, '烹饪': 0.0, '热水': 0.1, '电子设备': 0.9,  '洗衣烘干': 0.1, '工业设备': 0.0},
        '工业生产': {'照明': 1.0,  '空调_制冷': 0.2, '空调_制热': 0.2, '冰箱': 0.0, '烹饪': 0.0, '热水': 0.0, '电子设备': 0.3,  '洗衣烘干': 0.0, '工业设备': 1.0},
    }

    def get_state_probs(self, cohort, hour, is_weekend, temp, is_holiday=False,
                        school_in_session=True, hour_shift=0):
        """返回归一化状态概率字典。hour 为真实小时，内部按 hour_shift 前移。"""
        hour = int((hour - hour_shift) % 24)
        p = {'睡眠': 0, '外出工作': 0, '居家活动': 0, '烹饪': 0, '休闲娱乐': 0, '工业生产': 0}
        home_bias = 0.0
        if temp > 32:
            home_bias += (temp - 32) * 0.03
        elif temp < 5:
            home_bias += (5 - temp) * 0.02

        if cohort == '学生' and not school_in_session:
            is_weekend = True

        if cohort == '上班族':
            if is_weekend or is_holiday:
                if 0 <= hour < 8:    p['睡眠'] = 0.85
                elif 8 <= hour < 11: p['居家活动'] = 0.6; p['休闲娱乐'] = 0.3
                elif 11 <= hour < 13: p['烹饪'] = 0.6; p['居家活动'] = 0.3
                elif 13 <= hour < 18: p['休闲娱乐'] = 0.5; p['居家活动'] = 0.4
                elif 17 <= hour < 20: p['烹饪'] = 0.5; p['休闲娱乐'] = 0.4
                else: p['休闲娱乐'] = 0.5; p['居家活动'] = 0.3
            else:
                if 0 <= hour < 6:    p['睡眠'] = 0.95
                elif 6 <= hour < 8:  p['居家活动'] = 0.5; p['烹饪'] = 0.3
                elif 8 <= hour < 12: p['外出工作'] = 0.85
                elif 12 <= hour < 14: p['烹饪'] = 0.5; p['外出工作'] = 0.3
                elif 14 <= hour < 18: p['外出工作'] = 0.85
                elif 18 <= hour < 20: p['烹饪'] = 0.4; p['居家活动'] = 0.4
                elif 20 <= hour < 23: p['休闲娱乐'] = 0.6; p['居家活动'] = 0.3
                else: p['睡眠'] = 0.7; p['休闲娱乐'] = 0.2
        elif cohort == '学生':
            if is_weekend or is_holiday:
                if 0 <= hour < 9:    p['睡眠'] = 0.85
                elif 9 <= hour < 12: p['休闲娱乐'] = 0.5; p['居家活动'] = 0.4
                elif 11 <= hour < 13: p['烹饪'] = 0.5; p['休闲娱乐'] = 0.3
                elif 13 <= hour < 18: p['休闲娱乐'] = 0.6; p['居家活动'] = 0.3
                elif 17 <= hour < 20: p['烹饪'] = 0.4; p['休闲娱乐'] = 0.4
                else: p['休闲娱乐'] = 0.5; p['睡眠'] = 0.2
            else:
                if 0 <= hour < 6:    p['睡眠'] = 0.95
                elif 6 <= hour < 8:  p['居家活动'] = 0.5; p['烹饪'] = 0.3
                elif 8 <= hour < 12: p['外出工作'] = 0.85
                elif 12 <= hour < 14: p['烹饪'] = 0.5; p['休闲娱乐'] = 0.3
                elif 14 <= hour < 17: p['外出工作'] = 0.8
                elif 17 <= hour < 20: p['烹饪'] = 0.3; p['休闲娱乐'] = 0.4
                elif 20 <= hour < 23: p['休闲娱乐'] = 0.5; p['居家活动'] = 0.3
                else: p['睡眠'] = 0.7
        elif cohort == '老年人':
            if 0 <= hour < 6:    p['睡眠'] = 0.9
            elif 6 <= hour < 8:  p['居家活动'] = 0.6; p['烹饪'] = 0.2
            elif 8 <= hour < 11: p['居家活动'] = 0.5; p['休闲娱乐'] = 0.4
            elif 11 <= hour < 13: p['烹饪'] = 0.5; p['居家活动'] = 0.3
            elif 13 <= hour < 15: p['睡眠'] = 0.4; p['居家活动'] = 0.4
            elif 15 <= hour < 18: p['居家活动'] = 0.5; p['休闲娱乐'] = 0.4
            elif 17 <= hour < 20: p['烹饪'] = 0.5; p['居家活动'] = 0.3
            elif 20 <= hour < 22: p['休闲娱乐'] = 0.5; p['居家活动'] = 0.4
            else: p['睡眠'] = 0.85
        elif cohort == '居家办公':
            if 0 <= hour < 7:    p['睡眠'] = 0.9
            elif 7 <= hour < 9:  p['居家活动'] = 0.5; p['烹饪'] = 0.3
            elif 9 <= hour < 12: p['居家活动'] = 0.7; p['休闲娱乐'] = 0.2
            elif 12 <= hour < 14: p['烹饪'] = 0.5; p['居家活动'] = 0.3
            elif 14 <= hour < 18: p['居家活动'] = 0.7
            elif 18 <= hour < 20: p['烹饪'] = 0.4; p['休闲娱乐'] = 0.4
            elif 20 <= hour < 23: p['休闲娱乐'] = 0.6; p['居家活动'] = 0.3
            else: p['睡眠'] = 0.7
        elif cohort == '商业服务':
            if is_weekend:
                if 0 <= hour < 8:    p['睡眠'] = 0.7
                elif 8 <= hour < 10: p['居家活动'] = 0.5; p['烹饪'] = 0.3
                elif 10 <= hour < 22: p['外出工作'] = 0.7
                else: p['睡眠'] = 0.5; p['休闲娱乐'] = 0.3
            else:
                if 0 <= hour < 6:    p['睡眠'] = 0.8
                elif 6 <= hour < 9:  p['居家活动'] = 0.5; p['烹饪'] = 0.3
                elif 9 <= hour < 12: p['外出工作'] = 0.7
                elif 12 <= hour < 14: p['烹饪'] = 0.4; p['外出工作'] = 0.4
                elif 14 <= hour < 21: p['外出工作'] = 0.75
                elif 21 <= hour < 23: p['休闲娱乐'] = 0.5; p['居家活动'] = 0.3
                else: p['睡眠'] = 0.6
        elif cohort == '工业人口':
            if 8 <= hour < 16:   p['工业生产'] = 0.7; p['睡眠'] = 0.15; p['居家活动'] = 0.1
            elif 16 <= hour < 24: p['工业生产'] = 0.5; p['休闲娱乐'] = 0.25; p['居家活动'] = 0.15
            else: p['工业生产'] = 0.3; p['睡眠'] = 0.5; p['居家活动'] = 0.15

        if home_bias > 0 and cohort not in ['工业人口']:
            shift = min(home_bias, 0.3)
            if '外出工作' in p:
                moved = min(p['外出工作'], shift)
                p['外出工作'] -= moved
                p['居家活动'] += moved * 0.6
                p['休闲娱乐'] += moved * 0.4
        total = sum(p.values())
        if total > 0:
            p = {k: v / total for k, v in p.items()}
        return p


class WeatherResponse:
    """天气响应：空调开启率的 Sigmoid 非线性调制"""

    def ac_cooling_penetration(self, temp, cfg):
        if temp < cfg.ac_cool_temp_threshold:
            return 0.0
        x = (temp - cfg.ac_cool_temp_threshold) * cfg.ac_curve_steepness
        return cfg.ac_max_penetration / (1 + np.exp(-x))

    def ac_heating_penetration(self, temp, cfg):
        if temp > cfg.ac_heat_temp_threshold:
            return 0.0
        x = (cfg.ac_heat_temp_threshold - temp) * cfg.ac_curve_steepness
        return cfg.ac_max_penetration * 0.7 / (1 + np.exp(-x))


class DigitalTwinEngine:
    """主动端数字孪生引擎：人群行为 → 设备功率 → 总负荷（向量化聚合）"""

    def __init__(self, cfg: DTConfig):
        self.cfg = cfg
        self.behavior = BehaviorStateMachine()
        self.weather = WeatherResponse()
        self.device_power = cfg.device_power
        self.cohort_populations = {name: int(cfg.total_population * r)
                                   for name, r in cfg.cohort_ratios.items()}

    def _compute_cohort_load(self, cohort, hours, is_weekends, temps, is_holidays,
                             schools, years):
        n = len(hours)
        load = np.zeros(n)
        device_contrib = {dev: np.zeros(n) for dev in self.device_power}
        shift = self.cfg.hour_shift
        for i in range(n):
            pop = self.cfg.total_population * self.cfg.cohort_ratios_for_year(years[i])[cohort]
            sp = self.behavior.get_state_probs(cohort, int(hours[i]),
                                               bool(is_weekends[i]),
                                               float(temps[i]),
                                               bool(is_holidays[i]),
                                               school_in_session=bool(schools[i]),
                                               hour_shift=shift)
            device_probs = {dev: 0.0 for dev in self.device_power}
            for state, sp_val in sp.items():
                state_dev = self.behavior.STATE_DEVICE_PROBS.get(state, {})
                for dev, dp in state_dev.items():
                    device_probs[dev] += sp_val * dp
            device_probs['空调_制冷'] *= self.weather.ac_cooling_penetration(temps[i], self.cfg)
            device_probs['空调_制热'] *= self.weather.ac_heating_penetration(temps[i], self.cfg)
            for dev, prob in device_probs.items():
                power_mw = self.device_power[dev] * prob * pop / 1e6
                load[i] += power_mw
                device_contrib[dev][i] = power_mw
        return load, device_contrib

    def simulate(self, weather_df):
        """输入: 含 temp/hour/is_weekend/is_holiday(/school) 列的 DataFrame
        输出: (总负荷数组, {群体: {设备: 数组}} 分解)"""
        n = len(weather_df)
        total_load = np.zeros(n)
        breakdown = {}
        hours = weather_df['hour'].values
        is_weekends = weather_df['is_weekend'].values
        temps = weather_df['temp'].values
        is_holidays = weather_df['is_holiday'].values
        schools = weather_df['school'].values if 'school' in weather_df.columns else np.ones(n)
        years = weather_df['year'].values if 'year' in weather_df.columns else np.full(n, 2020)
        for cohort in self.cohort_populations:
            cl, dc = self._compute_cohort_load(
                cohort, hours, is_weekends, temps, is_holidays, schools, years)
            total_load += cl
            breakdown[cohort] = dc
        return total_load, breakdown

    def simulate_ac_weights(self, weather_df):
        """预计算空调相关权重（MW / 单位开启率），供干预模拟闭式瞬时计算。

        与 _compute_cohort_load 同一套行为状态机逻辑，但只提取空调设备在
        天气调制【之前】的加权功率系数：w = device_power × Σ(状态概率×设备概率) × pop / 1e6
        这样 阈值变化 的节能量可写成  Σ w × (pen_old - pen_new)，无需重跑引擎。
        """
        n = len(weather_df)
        hours = weather_df['hour'].values
        is_weekends = weather_df['is_weekend'].values
        temps = weather_df['temp'].values
        is_holidays = weather_df['is_holiday'].values
        schools = weather_df['school'].values if 'school' in weather_df.columns else np.ones(n)
        years = weather_df['year'].values if 'year' in weather_df.columns else np.full(n, 2020)
        cohorts = list(self.cohort_populations.keys())
        w_cool = {c: np.zeros(n) for c in cohorts}
        w_heat = {c: np.zeros(n) for c in cohorts}
        shift = self.cfg.hour_shift
        for cohort in cohorts:
            for i in range(n):
                pop = self.cfg.total_population * self.cfg.cohort_ratios_for_year(years[i])[cohort]
                sp = self.behavior.get_state_probs(cohort, int(hours[i]),
                                                   bool(is_weekends[i]),
                                                   float(temps[i]),
                                                   bool(is_holidays[i]),
                                                   school_in_session=bool(schools[i]),
                                                   hour_shift=shift)
                p_cool = p_heat = 0.0
                for state, sp_val in sp.items():
                    sd = self.behavior.STATE_DEVICE_PROBS.get(state, {})
                    p_cool += sp_val * sd.get('空调_制冷', 0.0)
                    p_heat += sp_val * sd.get('空调_制热', 0.0)
                w_cool[cohort][i] = self.device_power['空调_制冷'] * p_cool * pop / 1e6
                w_heat[cohort][i] = self.device_power['空调_制热'] * p_heat * pop / 1e6
        return {'cohorts': cohorts, 'w_cool': w_cool, 'w_heat': w_heat}
