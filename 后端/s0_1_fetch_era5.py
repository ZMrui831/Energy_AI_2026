# -*- coding: utf-8 -*-
import os, time, requests
import pandas as pd

BASE = "https://archive-api.open-meteo.com/v1/archive"
VARS = ("temperature_2m,relative_humidity_2m,dewpoint_2m,precipitation,"
        "surface_pressure,cloud_cover,wind_speed_10m,shortwave_radiation")
VAR_LIST = ["temperature_2m","relative_humidity_2m","dewpoint_2m","precipitation",
            "surface_pressure","cloud_cover","wind_speed_10m","shortwave_radiation"]
CITIES = {"toc": (9.0894, -79.3831),
          "san": (8.1000, -80.9830),
          "dav": (8.4380, -82.4240)}
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")

MAIN = [("2015-01-03","2015-12-31"),("2016-01-01","2016-12-31"),
        ("2017-01-01","2017-12-31"),("2018-01-01","2018-12-31"),
        ("2019-01-01","2019-12-31"),("2020-01-01","2020-06-27")]
EXT  = [("2020-07-01","2020-12-31"),("2021-01-01","2021-12-31"),
        ("2022-01-01","2022-12-31"),("2023-01-01","2023-12-31"),
        ("2024-01-01","2024-12-31")]

def fetch(city, start, end, retries=4):
    lat, lon = CITIES[city]
    url = (f"{BASE}?latitude={lat}&longitude={lon}"
           f"&start_date={start}&end_date={end}&hourly={VARS}&timezone=UTC")
    for i in range(retries):
        try:
            r = requests.get(url, timeout=90, headers={"User-Agent": "Mozilla/5.0"})
            r.raise_for_status()
            return r.json()
        except Exception as e:
            print(f"retry {i+1} {city} {start}: {e}")
            time.sleep(4 * (i + 1))
    return None

def run(segments, out_path):
    frames = []
    for seg in segments:
        for city in CITIES:
            d = fetch(city, seg[0], seg[1])
            if d is None:
                continue
            h = d["hourly"]
            rec = pd.DataFrame({"datetime_utc": h["time"], "city": city})
            for v in VAR_LIST:
                rec[v] = h[v]
            frames.append(rec)
            time.sleep(0.6)
    if frames:
        df = pd.concat(frames, ignore_index=True)
        df.to_csv(out_path, index=False, encoding="utf-8")
        return df
    return None

if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    run(MAIN, os.path.join(OUT_DIR, "era5_weather_2015_2020.csv"))
    run(EXT,  os.path.join(OUT_DIR, "era5_weather_2020_2024.csv"))
