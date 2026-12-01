# -*- coding: utf-8 -*-
"""S0-4: 世行宏观因子 → data/macro_panama.csv（可审计来源）"""
import requests, pandas as pd, time

API = "https://api.worldbank.org/v2/country/PAN/indicator/{ind}?format=json&per_page=20&date=2015:2024"
INDS = {
    "NY.GDP.MKTP.CD":   "gdp_usd",
    "NY.GDP.MKTP.KD.ZG": "gdp_growth_pct",
    "SP.POP.TOTL":       "pop",
    "NV.SRV.TOTL.ZS":    "service_pct",
    "NV.IND.TOTL.ZS":    "industry_pct",
    "NV.AGR.TOTL.ZS":    "agriculture_pct",
}
out = {}
for ind, name in INDS.items():
    url = API.format(ind=ind)
    try:
        r = requests.get(url, timeout=60, headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        j = r.json()
        rows = {d["date"]: d["value"] for d in j[1] if d.get("value") is not None}
        out[name] = rows
        print(f"  {name}: {len(rows)} 年 (2015~{max(rows) if rows else '-'})")
    except Exception as e:
        print(f"  !! {name} 失败: {e}")
    time.sleep(0.5)

years = [str(y) for y in range(2015, 2025)]
df = pd.DataFrame({"year": [int(y) for y in years]})
for name in INDS.values():
    df[name] = [out.get(name, {}).get(y) for y in years]
# COVID 冲击哑变量（2020-03 起，按文档 5.5）
df["covid_dummy"] = [1 if int(y) >= 2020 else 0 for y in years]
# 布伦特油价：公开月频源需 API key，标注待补（S3 前从 EIA/FRED 补）
df["brent_usd_monthly_avg"] = None
df.to_csv(r"C:\Users\54958\Desktop\Jackpot\data\macro_panama.csv", index=False, encoding="utf-8")
print("\nmacro_panama.csv 已写:")
print(df.to_string(index=False))
print("\n来源: 世界银行 WDI API (api.worldbank.org, PAN, 2015-2024)")
