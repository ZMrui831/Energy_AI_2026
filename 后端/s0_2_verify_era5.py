# -*- coding: utf-8 -*-
"""S0-2: 验证 ERA5 单位假设 + 温度对齐 corr（决定差分逻辑）"""
import pandas as pd

era = pd.read_csv(r"C:\Users\54958\Desktop\Jackpot\data\era5_weather_2015_2020.csv",
                  parse_dates=["datetime_utc"])
toc = era[era["city"] == "toc"].copy()
print("ERA5 toc 行数:", len(toc))

# 1) 单位假设验证
print("\n=== 单位验证（决定是否差分）===")
for v in ["precipitation", "shortwave_radiation", "cloud_cover", "surface_pressure"]:
    s = toc[v]
    print(f"  {v}: min={s.min():.3f} max={s.max():.3f} mean={s.mean():.3f}  >0占比={100*(s>0).mean():.1f}%")

# 降水是否有逐小时累计特征（无缺失、值域小 → 小时累计，无需差分）
p = toc["precipitation"]
print("  降水非零样例:", p[p > 0].head(5).tolist())

# 辐射夜间应为0，白天>0（平均 W/m² 特征）
r = toc["shortwave_radiation"]
print("  辐射: 夜间(UTC+5=0时)样本前5:", r.head(5).tolist())

# 2) 时区对齐 + 温度 corr
print("\n=== 时区对齐与温度相关性 ===")
toc["datetime_local"] = toc["datetime_utc"] - pd.Timedelta(hours=5)
csv = pd.read_csv(r"C:\Users\54958\Desktop\Jackpot\data\continuous dataset.csv",
                  parse_dates=["datetime"])
print("CSV 时间:", csv["datetime"].min(), "~", csv["datetime"].max())
print("ERA5本地 时间:", toc["datetime_local"].min(), "~", toc["datetime_local"].max())

m = pd.merge(csv[["datetime", "T2M_toc", "nat_demand"]],
             toc[["datetime_local", "temperature_2m"]],
             left_on="datetime", right_on="datetime_local", how="inner")
print("融合行数:", len(m), "/ CSV", len(csv))
print("温度 corr(ERA5 vs CSV T2M_toc):", round(m["temperature_2m"].corr(m["T2M_toc"]), 4))
print("温度 ERA5 均值:", round(m["temperature_2m"].mean(), 2), "CSV 均值:", round(m["T2M_toc"].mean(), 2))
diff = (m["temperature_2m"] - m["T2M_toc"]).abs()
print("温度绝对差: 均值 %.2f / P95 %.2f / max %.2f" % (diff.mean(), diff.quantile(0.95), diff.max()))
