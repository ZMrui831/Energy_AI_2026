"""Validate frozen experiments and build static files for the optional WebUI replay."""

import argparse
import csv
from collections import defaultdict
from datetime import datetime, timedelta
from io import StringIO
import json
from math import isclose, isfinite, sqrt
from pathlib import Path
from statistics import fmean


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA = PROJECT_ROOT / "data" / "frozen" / "audit_event_twin_6x6x9"
RUN_19 = DATA / "service_twin2_20261130_223307_faa0f5"
RUN_20 = DATA / "peak20_20261201_080833_54c722"
RUN_22 = DATA / "peak22_lstm_quantiles_20261201_123442_196790"
RUN_23 = DATA / "peak23_three_stage_20261201_124939_268016"
START = datetime(2020, 3, 26)
SAMPLES = 48 * 24
STEP = timedelta(hours=1)
EPSILON = 1e-7
MODEL_FIELDS = ("no_twin_mw", "service_twin_mw", "peak20_mw")
STRATEGIES = {
    "A": "无孪生点预测＋均匀备用",
    "B": "孪生与峰值校正＋均匀备用",
    "C": "同一校正点预测＋区间逐时备用",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def series(path):
    output = {}
    previous = None
    for row in read_csv(path):
        stamp = datetime.fromisoformat(row["datetime"])
        require(previous is None or stamp - previous == STEP, f"{path.name}: 不连续或重复 {stamp}")
        output[stamp] = row
        previous = stamp
    return output


def number(row, key):
    value = float(row[key])
    require(isfinite(value), f"{key} 非有限数值")
    return value


def near(a, b, label, tolerance=EPSILON):
    require(isclose(a, b, rel_tol=0, abs_tol=tolerance), f"{label}: {a} != {b}")


def build_hourly():
    source19 = series(RUN_19 / "hourly_predictions.csv")
    source20 = series(RUN_20 / "hourly_predictions.csv")
    source22 = series(RUN_22 / "逐时分位数与备用.csv")
    source23 = series(RUN_23 / "逐时明细.csv")
    expected = list(START + i * STEP for i in range(SAMPLES))
    require(list(source23) == expected and list(source22) == expected, "22/23 号逐时窗口不一致")
    require(list(source19) == list(source20) and len(source20) == 4273, "19/20 号逐时窗口不一致")
    hourly = []
    for stamp, raw in source23.items():
        row = {
            "datetime": stamp.isoformat(sep=" "),
            "actual_mw": number(raw, "y"),
            "no_twin_mw": number(raw, "LSTM_NoTwin"),
            "service_twin_mw": number(raw, "LSTM_ServiceTwin"),
            "peak20_mw": number(raw, "point20"),
            "correction_mw": number(raw, "correction_mw"),
            "q10_raw_mw": number(raw, "q10_raw"),
            "q50_raw_mw": number(raw, "q50_raw"),
            "q90_raw_mw": number(raw, "q90_raw"),
            "q90_shift_mw": number(raw, "q90_shift"),
            "calibrated_upper_mw": number(raw, "U"),
            "central_lower_mw": number(raw, "L_central"),
            "central_upper_mw": number(raw, "U_central"),
            "uniform_reserve_mw": number(raw, "B每日同预算均匀"),
            "interval_reserve_mw": number(raw, "C区间备用"),
        }
        actual = row["actual_mw"]
        require(actual > 0, "实测负荷必须为正")
        for old in (source19[stamp], source20[stamp], source22[stamp]):
            near(actual, number(old, "y"), "实测负荷")
        for field, key in zip(MODEL_FIELDS, ("LSTM_NoTwin", "LSTM_ServiceTwin", "LSTM_Peak20")):
            near(row[field], number(source20[stamp], key), field)
        for field, key in zip(MODEL_FIELDS[:2], ("LSTM_NoTwin", "LSTM_ServiceTwin")):
            near(row[field], number(source19[stamp], key), field)
        for key in ("q10_raw", "q50_raw", "q90_raw", "q90_shift"):
            near(row[f"{key}_mw"], number(source22[stamp], key), key)
        near(row["service_twin_mw"] + row["correction_mw"], row["peak20_mw"], "20号校正")
        near(row["q50_raw_mw"] + row["correction_mw"], row["peak20_mw"], "平移中位数", 0.0002)
        require(row["central_lower_mw"] <= row["central_upper_mw"], "双侧区间边界交叉")
        reference_reserve = min(60.0, max(0.0, row["calibrated_upper_mw"] - row["peak20_mw"]))
        near(reference_reserve, row["interval_reserve_mw"], "C组备用量")
        points = (row["no_twin_mw"], row["peak20_mw"], row["peak20_mw"])
        reserves = (row["uniform_reserve_mw"], row["uniform_reserve_mw"], row["interval_reserve_mw"])
        for key, point, reserve in zip(STRATEGIES, points, reserves):
            supply = point + reserve
            row[f"{key}_supply_mw"] = supply
            row[f"{key}_gap_mw"] = max(0.0, actual - supply)
        near(row["B_gap_mw"], number(raw, "B每日同预算均匀_剩余缺口_MW"), "B组缺口")
        near(row["C_gap_mw"], number(raw, "C区间备用_剩余缺口_MW"), "C组缺口")
        hourly.append(row)
    return hourly


def peak_metrics(hourly, days, field):
    abs_errors = [abs(row[field] - row["actual_mw"]) for row in hourly]
    size_errors, peak_hour_errors, peak_time_diffs, near_peak_errors = [], [], [], []
    for rows in days.values():
        true_peak_index = max(range(24), key=lambda i: rows[i]["actual_mw"])
        pred_peak_index = max(range(24), key=lambda i: rows[i][field])
        actual_peak = rows[true_peak_index]["actual_mw"]
        size_errors.append(abs(rows[pred_peak_index][field] - actual_peak))
        peak_hour_errors.append(abs(rows[true_peak_index][field] - actual_peak))
        peak_time_diffs.append(abs(pred_peak_index - true_peak_index))
        near_peak_errors.extend(abs(row[field] - row["actual_mw"]) for row in rows
                                if row["actual_mw"] >= 0.95 * actual_peak)
    return dict(
        mape_pct=100 * fmean(e / row["actual_mw"] for e, row in zip(abs_errors, hourly)),
        mae_mw=fmean(abs_errors), rmse_mw=sqrt(fmean(e * e for e in abs_errors)),
        peak_size_mae_mw=fmean(size_errors), true_peak_hour_mae_mw=fmean(peak_hour_errors),
        near_peak_mae_mw=fmean(near_peak_errors), peak_time_error_h=fmean(peak_time_diffs),
    )


def coverage(hourly, upper, lower=None):
    count = sum(row["actual_mw"] <= row[upper] and
                (lower is None or row[lower] <= row["actual_mw"]) for row in hourly)
    return {"covered_hours": count, "pct": 100 * count / len(hourly)}


def build_summary(hourly):
    days = defaultdict(list)
    for row in hourly:
        days[row["datetime"][:10]].append(row)
    daily = []
    for date, rows in days.items():
        require(len(rows) == 24, f"{date} 不是完整日")
        budget = sum(row["uniform_reserve_mw"] for row in rows)
        near(budget, sum(row["interval_reserve_mw"] for row in rows), f"{date} 每日等预算")
        daily.append({"date": date, "shared_budget_mw_h": budget,
                      **{f"{key}_gap_mwh": sum(row[f"{key}_gap_mw"] for row in rows)
                         for key in STRATEGIES}})
    peak_reference = read_csv(RUN_23 / "点预测与峰值.csv")
    point = {}
    for field, old in zip(MODEL_FIELDS, peak_reference):
        metrics = peak_metrics(hourly, days, field)
        names = ("MAPE_pct", "MAE_MW", "RMSE_MW", "日峰值大小_MAE_MW",
                 "真实峰时_MAE_MW", "近峰_MAE_MW", "峰时偏差_h")
        for value, name in zip(metrics.values(), names):
            near(value, number(old, name), name)
        point[field] = metrics
    supply = {}
    for key, label in STRATEGIES.items():
        gaps = [row[f"{key}_gap_mw"] for row in hourly]
        gap_hours = sum(gap > EPSILON for gap in gaps)
        supply[key] = dict(label=label, supply_coverage_pct=100 * (1 - gap_hours / SAMPLES),
                           gap_hours=gap_hours, gap_mwh=sum(gaps), max_gap_mw=max(gaps))
    for key, old in zip(STRATEGIES, ((307, 4166.28), (199, 2147.61), (95, 866.00))):
        require(supply[key]["gap_hours"] == old[0], f"{key} 缺口小时不符 PPT")
        near(supply[key]["gap_mwh"], old[1], f"{key} 模拟缺口与 PPT", 0.005)
    counts = {
        "lstm_raw_one_sided": coverage(hourly, "q90_raw_mw"),
        "shifted_lstm_one_sided": coverage(hourly, "q90_shift_mw"),
        "calibrated_one_sided": coverage(hourly, "calibrated_upper_mw"),
        "calibrated_central": coverage(hourly, "central_upper_mw", "central_lower_mw"),
    }
    require([v["covered_hours"] for v in counts.values()] == [833, 899, 1057, 1048], "区间覆盖复算不一致")
    summary = {
        "id": "panama_load_change_replay_2020",
        "label": "负荷变化期历史回放",
        "menu_default_enabled": False,
        "start": hourly[0]["datetime"], "end_inclusive": hourly[-1]["datetime"],
        "n_hours": SAMPLES, "n_days": len(days),
        "clock": "源数据巴拿马本地钟点，无时区后缀，前端保留原钟点",
        "point_metrics": point, "interval_coverage": counts,
        "reserve_replay": {
            "strategies": supply, "shared_budget_mw_h": sum(row["shared_budget_mw_h"] for row in daily),
            "b_to_c_gap_reduction_pct": 100 * (1 - supply["C"]["gap_mwh"] / supply["B"]["gap_mwh"]),
            "b_to_c_extra_covered_hours": supply["B"]["gap_hours"] - supply["C"]["gap_hours"],
            "cap_mw": 60,
            "scope": "当日完整预测评分上的等量备用历史回放，缺口为模拟值",
        },
        "ppt_examples": {"peak": ["2020-04-16", "2020-04-17"], "reserve": ["2020-05-05"]},
    }
    return summary, daily


def csv_text(rows):
    output = StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="仅对照已发布文件，不写入")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "data" / "webui_ready")
    args = parser.parse_args()
    hourly = build_hourly()
    summary, daily = build_summary(hourly)
    files = {
        "replay_hourly.csv": csv_text(hourly),
        "reserve_daily.csv": csv_text(daily),
        "replay_summary.json": json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
    }
    if not args.check:
        args.output.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        target = args.output / name
        if args.check:
            require(target.read_text(encoding="utf-8") == content, f"{target} 与复算不一致")
        else:
            target.write_text(content, encoding="utf-8", newline="\n")
    print(f"通过：{len(hourly)} 小时、{len(daily)} 天，19/20/22/23 号逐时对齐及每日等预算。")


if __name__ == "__main__":
    main()
