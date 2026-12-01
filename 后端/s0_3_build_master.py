# -*- coding: utf-8 -*-
import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
OUT = os.path.join(HERE, "..", "figures")
os.makedirs(OUT, exist_ok=True)

csv = pd.read_csv(os.path.join(DATA, "continuous dataset.csv"), parse_dates=["datetime"])
era = pd.read_csv(os.path.join(DATA, "era5_weather_2015_2020.csv"), parse_dates=["datetime_utc"])
era["datetime_local"] = era["datetime_utc"] - pd.Timedelta(hours=5)
era_piv = era.pivot_table(index="datetime_local", columns="city", values=[
    "temperature_2m", "relative_humidity_2m", "dewpoint_2m", "precipitation",
    "surface_pressure", "cloud_cover", "wind_speed_10m", "shortwave_radiation"])
era_piv.columns = [f"era5_{v}_{c}" for v, c in era_piv.columns]
era_piv = era_piv.reset_index()

m = pd.merge(csv, era_piv, left_on="datetime", right_on="datetime_local", how="inner")
assert len(m) == len(csv), f"merge length mismatch {len(m)} vs {len(csv)}"
m = m.drop(columns=["datetime_local"])
m.to_csv(os.path.join(DATA, "master_dataset.csv"), index=False, encoding="utf-8")

fig, ax = plt.subplots(figsize=(7, 5.5))
sc = ax.scatter(m["T2M_toc"], m["era5_temperature_2m_toc"], c=m["datetime"].dt.year,
                s=4, alpha=0.4, cmap="viridis")
ax.plot([20, 36], [20, 36], "r--", lw=1, label="1:1")
corr = m["T2M_toc"].corr(m["era5_temperature_2m_toc"])
ax.set_xlabel("Observed T2M_toc (C)")
ax.set_ylabel("ERA5 temperature (C)")
ax.set_title(f"Temperature consistency (corr={corr:.3f})")
fig.colorbar(sc, ax=ax, label="Year")
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig_temp_consistency.png"), dpi=150)
plt.close()

mm = m.groupby(m["datetime"].dt.month)["era5_precipitation_toc"].mean()
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.bar(range(1, 13), mm.values, color="#C00000", alpha=0.85)
ax.set_xticks(range(1, 13))
ax.set_xlabel("Month")
ax.set_ylabel("Mean hourly precipitation (mm/h)")
ax.set_title("Panama monthly precipitation (wet season May-Nov)")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig_precip_monthly.png"), dpi=150)
plt.close()

hr = m["datetime"].dt.hour
rad = m.groupby(hr)["era5_shortwave_radiation_toc"].mean()
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(rad.index, rad.values, color="#C00000", lw=2, marker="o", ms=3)
ax.set_xlabel("Hour (local)")
ax.set_ylabel("Mean shortwave radiation (W/m^2)")
ax.set_title("Solar radiation diurnal cycle")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig_radiation_diurnal.png"), dpi=150)
plt.close()
