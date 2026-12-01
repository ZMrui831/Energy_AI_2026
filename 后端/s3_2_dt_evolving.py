# -*- coding: utf-8 -*-
from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'webui'))

import numpy as np
import pandas as pd
from app.dt_engine import DigitalTwinEngine

COHORT_ORDER = ['上班族', '学生', '老年人', '居家办公', '商业服务', '工业人口']


class EvolvingTwinEngine(DigitalTwinEngine):
    def __init__(self, cfg, evolver=None):
        super().__init__(cfg)
        self.evolver = evolver

    def _cohort_load(self, cohort, hours, is_weekends, temps,
                     is_holidays, schools, pop_series, ac_pen_series):
        n = len(hours)
        load = np.zeros(n)
        device_contrib = {dev: np.zeros(n) for dev in self.device_power}
        shift = self.cfg.hour_shift
        for i in range(n):
            pop = float(pop_series[i])
            pen = float(ac_pen_series[i])
            sp = self.behavior.get_state_probs(
                cohort, int(hours[i]), bool(is_weekends[i]),
                float(temps[i]), bool(is_holidays[i]),
                school_in_session=bool(schools[i]), hour_shift=shift)
            device_probs = {dev: 0.0 for dev in self.device_power}
            for state, sp_val in sp.items():
                for dev, dp in self.behavior.STATE_DEVICE_PROBS.get(state, {}).items():
                    device_probs[dev] += sp_val * dp
            cool_pen = self.weather.ac_cooling_penetration(temps[i], self.cfg)
            heat_pen = self.weather.ac_heating_penetration(temps[i], self.cfg)
            device_probs['空调_制冷'] *= cool_pen * (pen / self.cfg.ac_max_penetration)
            device_probs['空调_制热'] *= heat_pen * (pen / self.cfg.ac_max_penetration)
            for dev, prob in device_probs.items():
                power_mw = self.device_power[dev] * prob * pop / 1e6
                load[i] += power_mw
                device_contrib[dev][i] = power_mw
        return load, device_contrib

    def simulate(self, weather_df):
        if self.evolver is not None and 'datetime' in weather_df.columns:
            dts = pd.to_datetime(weather_df['datetime'])
            ps = self.evolver.param_series(dts)
            return self._sim_evolving(weather_df, ps)
        return super().simulate(weather_df)

    def _sim_evolving(self, weather_df, ps):
        n = len(weather_df)
        total_load = np.zeros(n)
        breakdown = {}
        hours = weather_df['hour'].values
        is_weekends = weather_df['is_weekend'].values
        temps = weather_df['temp'].values
        is_holidays = weather_df['is_holiday'].values
        schools = weather_df['school'].values if 'school' in weather_df.columns else np.ones(n)
        pop_total = ps['total_population']
        ratio_mat = ps['cohort_ratios']
        ac_pen = ps['ac_max_penetration']
        for ci, cohort in enumerate(COHORT_ORDER):
            cl, dc = self._cohort_load(
                cohort, hours, is_weekends, temps, is_holidays, schools,
                pop_total * ratio_mat[:, ci], ac_pen)
            total_load += cl
            breakdown[cohort] = dc
        return total_load, breakdown
