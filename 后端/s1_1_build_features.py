# -*- coding: utf-8 -*-
import os, json
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
m = pd.read_csv(os.path.join(DATA, "master_dataset.csv"), parse_dates=['datetime'])

dt = m['datetime']
load = m['nat_demand'].astype(float)
T = m['era5_temperature_2m_toc'].astype(float)
RH = m['era5_relative_humidity_2m_toc'].astype(float)

feat = pd.DataFrame(index=m.index)

# calendar features
feat['hour_sin'] = np.sin(2 * np.pi * dt.dt.hour / 24)
feat['hour_cos'] = np.cos(2 * np.pi * dt.dt.hour / 24)
feat['dow_sin'] = np.sin(2 * np.pi * dt.dt.dayofweek / 7)
feat['dow_cos'] = np.cos(2 * np.pi * dt.dt.dayofweek / 7)
feat['month_sin'] = np.sin(2 * np.pi * dt.dt.month / 12)
feat['month_cos'] = np.cos(2 * np.pi * dt.dt.month / 12)
feat['is_weekend'] = (dt.dt.dayofweek >= 5).astype(float)
feat['is_holiday'] = m['holiday'].astype(float)
feat['school_period'] = m['school'].astype(float)

# load dynamics
for lag in [1, 2, 24, 48, 168]:
    feat[f'lag_{lag}'] = load.shift(lag)
feat['roll_mean_24'] = load.rolling(24, min_periods=1).mean()
feat['roll_max_24'] = load.rolling(24, min_periods=1).max()

# thermodynamics
feat['temp_ma24'] = T.rolling(24, min_periods=1).mean()
feat['CDD'] = np.maximum(T - 26.0, 0.0)
feat['HDD'] = np.maximum(18.0 - T, 0.0)
w = (RH / 100.0) * 6.112 * np.exp(17.67 * T / (T + 243.5)) / (461.5 * (T + 273.15))
feat['enthalpy'] = 1.006 * T + w * (2501.0 + 1.86 * T)
feat['THI'] = T - 0.55 * (1 - RH / 100.0) * (T - 14.5)

# exogenous ERA5
feat['era5_temp_san'] = m['era5_temperature_2m_san']
feat['era5_temp_dav'] = m['era5_temperature_2m_dav']
feat['era5_rh_toc'] = m['era5_relative_humidity_2m_toc']
feat['era5_dewpoint_toc'] = m['era5_dewpoint_2m_toc']
feat['era5_precip_toc'] = m['era5_precipitation_toc']
feat['era5_rad_toc'] = m['era5_shortwave_radiation_toc']
feat['era5_cloud_toc'] = m['era5_cloud_cover_toc']
feat['era5_pressure_toc'] = m['era5_surface_pressure_toc']
feat['era5_wind_toc'] = m['era5_wind_speed_10m_toc']

out = pd.concat([dt.rename('datetime'), load.rename('load'), feat], axis=1)
out = out.dropna().reset_index(drop=True)
out.to_csv(os.path.join(DATA, "feature_matrix.csv"), index=False, encoding='utf-8')

meta = {
    'n_rows': len(out),
    'n_features': len(feat.columns),
    'time_range': [str(out['datetime'].min()), str(out['datetime'].max())],
    'groups': {
        'A': ['hour_sin', 'hour_cos', 'dow_sin', 'dow_cos', 'month_sin', 'month_cos',
              'is_weekend', 'is_holiday', 'school_period'],
        'B': ['lag_1', 'lag_2', 'lag_24', 'lag_48', 'lag_168', 'roll_mean_24', 'roll_max_24'],
        'C': ['temp_ma24', 'CDD', 'HDD', 'enthalpy', 'THI'],
        'D': ['era5_temp_san', 'era5_temp_dav', 'era5_rh_toc', 'era5_dewpoint_toc',
              'era5_precip_toc', 'era5_rad_toc', 'era5_cloud_toc', 'era5_pressure_toc', 'era5_wind_toc'],
    },
}
json.dump(meta, open(os.path.join(DATA, "feature_meta.json"), 'w', encoding='utf-8'),
          ensure_ascii=False, indent=2)
