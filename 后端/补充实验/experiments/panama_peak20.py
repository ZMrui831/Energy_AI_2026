"""Bounded, past-only peak-time bias correction for frozen V19 forecasts."""

from datetime import datetime
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd

import scenario_2020h1_experiment as ex

PROJECT_ROOT = Path(__file__).resolve().parents[3]
ROOT = PROJECT_ROOT / "data" / "frozen" / "audit_event_twin_6x6x9"
V19 = ROOT / "service_twin2_20261130_223307_faa0f5"
START = pd.Timestamp("2020-03-26")
END = pd.Timestamp("2020-05-13")
HISTORY_DAYS = 7
MIN_DAYS = 3
MAX_STEP_MW = 25.
SHRINK = .65
NEAR_RECENT_PEAK = .90
OLD = "LSTM_ServiceTwin"
NEW = "LSTM_Peak20"
# Both absolute prediction errors and peak timing are evaluated against V19.
TOLERANCE = {"near_peak_mae_mw": .45, "mape_pct": .04, "mae_mw": .50, "rmse_mw": .50,
             "evening_absolute_bias_mw": .95, "peak_time_mae_hours": .10}


def load_replay():
    frame = pd.read_csv(V19 / "hourly_predictions.csv", parse_dates=["datetime"],
                        usecols=["datetime", "y", "LSTM_NoTwin", OLD])
    ex.hourly_index(frame.datetime, "V19 forecast timestamp")
    assert len(frame) == 4273
    assert frame.datetime.iloc[0] == pd.Timestamp("2020-01-01")
    assert frame.datetime.iloc[-1] == pd.Timestamp("2020-06-27")
    assert np.isfinite(frame[["y", "LSTM_NoTwin", OLD]].to_numpy()).all()
    return frame


def neighborhoods(hours):
    return {max(0, min(23, int(hour) + step)) for hour in hours for step in (-1, 0, 1)}


def correct(frame):
    result = frame.copy()
    result[NEW] = result[OLD]
    result["candidate_peak_hour"] = False
    result["high_load_gate"] = False
    result["correction_mw"] = 0.
    day_index = result.datetime.dt.normalize()
    days, hour_records = [], []
    for day in pd.date_range(START, END - pd.Timedelta(days=1)):
        # Begin only when complete days under the prescribed regime have been observed.
        history_start = max(START, day - pd.Timedelta(days=HISTORY_DAYS))
        past = result.loc[(result.datetime >= history_start) & (result.datetime < day)]
        counts = past.groupby(past.datetime.dt.normalize()).size()
        past = past.loc[past.datetime.dt.normalize().isin(counts[counts == 24].index)]
        n_days = len(past) // 24
        if n_days < MIN_DAYS:
            days.append(dict(date=str(day.date()), historical_days=n_days, active=False))
            continue
        actual = past.groupby(past.datetime.dt.normalize())["y"]
        predicted = past.groupby(past.datetime.dt.normalize())[OLD]
        typical_actual_hour = int(past.loc[actual.idxmax(), "datetime"].dt.hour.mode().iloc[0])
        typical_pred_hour = int(past.loc[predicted.idxmax(), "datetime"].dt.hour.mode().iloc[0])
        candidates = neighborhoods((typical_actual_hour, typical_pred_hour))
        floor = float(NEAR_RECENT_PEAK * actual.max().median())
        remainder = past["y"] - past[OLD]
        by_hour = remainder.groupby(past.datetime.dt.hour).median()
        # The intraday gate uses the current one-hour-ahead prediction only.
        # Raw predictions are the same values that were available at each issue time.
        mask = day_index.eq(day)
        hour = result.loc[mask, "datetime"].dt.hour
        is_candidate = hour.isin(candidates)
        is_high = result.loc[mask, OLD].ge(floor)
        correction = hour.map(by_hour).mul(SHRINK).clip(-MAX_STEP_MW, MAX_STEP_MW)
        correction = correction.where(is_candidate & is_high, 0.)
        result.loc[mask, "candidate_peak_hour"] = is_candidate
        result.loc[mask, "high_load_gate"] = is_high
        result.loc[mask, "correction_mw"] = correction
        result.loc[mask, NEW] = result.loc[mask, OLD] + correction
        days.append(dict(date=str(day.date()), historical_days=n_days, active=True,
                         latest_actual=str(past.datetime.max()),
                         typical_actual_peak_hour=typical_actual_hour,
                         typical_forecast_peak_hour=typical_pred_hour,
                         candidate_hours=",".join(map(str, sorted(candidates))),
                         gate_threshold_mw=floor, changed_hours=int(correction.ne(0).sum())))
        for h in sorted(candidates):
            hour_records.append(dict(date=str(day.date()), hour=h, recent_median_error_mw=by_hour.loc[h],
                                     allowed_correction_mw=float(np.clip(SHRINK * by_hour.loc[h], -MAX_STEP_MW, MAX_STEP_MW))))
    frozen = result.correction_mw.eq(0)
    np.testing.assert_array_equal(result.loc[frozen, NEW], result.loc[frozen, OLD])
    assert result.loc[~result.datetime.between(START, END, inclusive="left"), "correction_mw"].eq(0).all()
    assert result.loc[~(result.candidate_peak_hour & result.high_load_gate), "correction_mw"].eq(0).all()
    return result, pd.DataFrame(days), pd.DataFrame(hour_records)


def metric_rows(frame, period):
    rows, daily, excluded = [], [], []
    near = frame.y >= .95 * frame.groupby(frame.datetime.dt.normalize()).y.transform("max")
    night = frame.datetime.dt.hour.between(18, 23)
    for col in ("LSTM_NoTwin", OLD, NEW):
        errors = frame[col] - frame.y
        d, p, missing = ex.daily_peak_metrics(frame, {col: col})
        daily.append(d.assign(period=period))
        excluded.extend(missing)
        stat = ex.point_metrics(frame.y.to_numpy(), frame[col].to_numpy())
        rows.append(dict(period=period, model=col, **stat,
                         near_peak_mae_mw=float(errors[near].abs().mean()),
                         evening_under_mw=float(-errors[night].mean()),
                         evening_absolute_bias_mw=float(abs(errors[night].mean())),
                         peak_mae_mw=float(p.iloc[0].peak_mae_mw),
                         peak_time_mae_hours=float(p.iloc[0].peak_time_mae_hours)))
    assert not excluded
    return pd.DataFrame(rows), pd.concat(daily)


def acceptance(rows):
    index = rows.set_index("model")
    checks = []
    for key, tol in {"peak_mae_mw": 0., **TOLERANCE}.items():
        old, new = float(index.loc[OLD, key]), float(index.loc[NEW, key])
        passed = new < old if key == "peak_mae_mw" else new <= old + tol
        checks.append(dict(metric=key, v19=old, v20=new, change=new-old,
                           allowed_increase=tol, passed=passed))
    return pd.DataFrame(checks)


def dry_check():
    frame = load_replay()
    result, _, _ = correct(frame)
    cutoff = START + pd.Timedelta(days=10)
    altered = frame.copy()
    altered.loc[altered.datetime >= cutoff, "y"] += 100.
    comparison, _, _ = correct(altered)
    prior = result.datetime < cutoff + pd.Timedelta(days=1)
    np.testing.assert_array_equal(result.loc[prior, NEW], comparison.loc[prior, NEW])
    print("预检通过：4273小时、非候选预测不变、单小时修正上限、未来实测扰动。",
          "待正式回放评分。")
    assert (result.correction_mw.abs() <= MAX_STEP_MW).all()
    return frame


def run_experiment(frame):
    result, days, adjustments = correct(frame)
    trial = result[result.datetime.between(START, END, inclusive="left")].reset_index(drop=True)
    assert len(trial) == 48 * 24
    reference = pd.read_csv(V19 / "metrics_two_models.csv")
    reference = reference[(reference.period == "lockdown_primary") & (reference.model == OLD)].iloc[0]
    scores, daily = metric_rows(trial, "lockdown_primary")
    for k in ("peak_mae_mw", "near_peak_mae_mw", "mape_pct"):
        # The V19 hourly CSV serializes float32 predictions to decimal.
        np.testing.assert_allclose(scores.loc[scores.model.eq(OLD), k].iloc[0], reference[k], rtol=0., atol=1e-4)
    checks = acceptance(scores)
    full, full_daily = metric_rows(result.iloc[:-1].reset_index(drop=True), "all_complete_2020H1")
    out = ROOT / f"peak20_{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:6]}"
    out.mkdir(parents=True, exist_ok=False)
    pd.concat([scores, full]).to_csv(out / "metrics_three_versions.csv", index=False, encoding="utf-8-sig")
    pd.concat([daily, full_daily]).to_csv(out / "daily_peaks.csv", index=False, encoding="utf-8-sig")
    checks.to_csv(out / "v19_acceptance.csv", index=False, encoding="utf-8-sig")
    result.to_csv(out / "hourly_predictions.csv", index=False, encoding="utf-8-sig")
    days.to_csv(out / "daily_history_cutoff.csv", index=False, encoding="utf-8-sig")
    adjustments.to_csv(out / "daily_candidate_hours.csv", index=False, encoding="utf-8-sig")
    adopted = bool(checks.passed.all())
    ex.write_json(out / "protocol.json", dict(reference=str(V19), start=str(START), end_exclusive=str(END),
        history_days=HISTORY_DAYS, min_observed_days=MIN_DAYS, shrink=SHRINK, max_step_mw=MAX_STEP_MW,
        prediction_gate_fraction=NEAR_RECENT_PEAK, tolerance=TOLERANCE,
        changed_hours=int(trial.correction_mw.ne(0).sum()), evaluated_hours=len(trial),
        recommended_for_this_replay=NEW if adopted else OLD,
        caveat="Previously inspected historical window. Retrospective acceptance, not an online selector or guarantee."))
    print(scores[["model", "peak_mae_mw", "near_peak_mae_mw","mape_pct", "peak_time_mae_hours",
                  "evening_under_mw"]].round(3).to_string(index=False))
    print(checks.round(3).to_string(index=False))
    print("实际修正小时数", int(trial.correction_mw.ne(0).sum()), "/", len(trial))
    print("建议采用", "20号" if adopted else "19号")
    print("输出目录", out)
    return out
