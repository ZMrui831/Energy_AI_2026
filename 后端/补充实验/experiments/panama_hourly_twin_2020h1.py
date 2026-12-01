"""Three-model replay for a policy-stage and hour-dependent 6×6×9 twin."""

from datetime import datetime
from pathlib import Path
import shutil
from uuid import uuid4

import numpy as np
import pandas as pd

import panama_event_twin_2020h1 as previous
import scenario_2020h1_experiment as ex

OUTPUT = previous.ROOT / "audit_event_twin_6x6x9"
BASELINE_RUN = OUTPUT / "panama_event_20261130_211147_0fadfd"
MODELS = ("LSTM_NoTwin", "XGB_NoTwin", "LSTM_HourlyEventTwin")
STRENGTH = {"normal": 0.0, "curfew": 0.25, "closures": 0.65,
            "lockdown": 1.0, "reopen_1": 0.80, "reopen_2": 0.60}
# Each row covers [start, end): office, commercial and industrial active-state
# fractions displaced at full restriction, plus a residential equipment multiplier intensity.
# These values are scenario assumptions. The official report locates the strongest
# demand decline in 06:00–16:00 and documents a shift of the peak to the evening.
CLOCK_RULES = (
    (0, 6, 0.05, 0.12, 0.15, 0.05),
    (6, 10, 0.65, 0.65, 0.60, 0.15),
    (10, 16, 0.75, 0.80, 0.65, 0.25),
    (16, 18, 0.55, 0.55, 0.40, 0.55),
    (18, 22, 0.20, 0.30, 0.20, 1.00),
    (22, 24, 0.08, 0.18, 0.16, 0.40),
)
HOME_DEVICE_INCREMENT = {0: 0.20, 1: 0.25, 4: 0.10, 6: 0.25}
HOME_DAY_WEIGHTS = np.array([0.75, 0.15, 0.10])
HOME_EVENING_WEIGHTS = np.array([0.35, 0.20, 0.45])
IDLE_DEVICE_MULTIPLIER = 0.25


def transfer_activity(activity, group, origin, rate, destination, weights):
    moved = rate * activity[group, origin]
    activity[group, origin] -= moved
    activity[group, destination] += moved * weights


def transfer_to_idle(activity, devices, group, origin, rate):
    moved = rate * activity[group, origin]
    if moved == 0:
        return
    idle = activity[group, 0]
    low_usage = IDLE_DEVICE_MULTIPLIER * devices[group, origin]
    # Pool the two inactive subpopulations while keeping the six-state representation.
    devices[group, 0] = (idle * devices[group, 0] + moved * low_usage) / (idle + moved)
    activity[group, 0] += moved
    activity[group, origin] -= moved


def hourly_probabilities(ts, phase, baseline_activity, baseline_devices):
    activity, devices = baseline_activity.copy(), baseline_devices.copy()
    strength = STRENGTH[phase]
    _, _, office, commerce, industry, residential = next(
        rule for rule in CLOCK_RULES if rule[0] <= ts.hour < rule[1])
    evening = 18 <= ts.hour < 22
    weights = HOME_EVENING_WEIGHTS if evening else HOME_DAY_WEIGHTS
    school = 0.90 if ts >= previous.STOP_SCHOOL and 6 <= ts.hour < 17 else 0.0
    transfer_activity(activity, 0, 1, office * strength, slice(2, 5), weights)
    transfer_activity(activity, 1, 1, school, slice(2, 5), HOME_DAY_WEIGHTS)
    transfer_activity(activity, 3, 1, 0.30 * office * strength, slice(2, 5), weights)
    transfer_to_idle(activity, devices, 4, 1, commerce * strength)
    transfer_to_idle(activity, devices, 5, 5, industry * strength)
    if evening:
        # Keep the population fixed. Move part of the indoor evening activity to entertainment.
        for group, fraction in enumerate((0.20, 0.25, 0.08, 0.20)):
            transfer_activity(activity, group, 2, fraction * strength, 4, 1.0)
    for dev, increment in HOME_DEVICE_INCREMENT.items():
        devices[:4, 2:5, dev] *= 1 + residential * strength * increment
    devices[4, 1, [0, 1, 6]] *= 1 - 0.20 * commerce * strength
    devices[5, 5, 8] *= 1 - 0.10 * industry * strength
    return activity, np.clip(devices, 0., 1.)


def prepare():
    prepared, curves, payload = previous.dry_check()
    dt = previous.import_script("v5_hourly_behavior", previous.ENGINE)
    annual_module = previous.import_script("v5_hourly_annual", previous.EVOLVER)
    annual = annual_module.Evolver(str(previous.DATA / "macro_panama.csv")).params_at_year(2019)
    config = dt.DTConfig()
    times = pd.DatetimeIndex(payload["datetime"])
    temp = pd.read_csv(previous.DATA / "master_dataset.csv", parse_dates=["datetime"],
                       usecols=["datetime", "era5_temperature_2m_toc"])
    aligned = temp.set_index("datetime").reindex(times).rename(columns={"era5_temperature_2m_toc": "temp"})
    assert np.isfinite(aligned.temp).all()
    activity, conditional, power = [], [], []
    for i, row in enumerate(aligned.itertuples()):
        p, d = hourly_probabilities(row.Index, payload["phase"][i],
                                    payload["prior_activity"][i], payload["prior_conditional_device"][i])
        activity.append(p)
        conditional.append(d)
        power.append(previous.expected_load(p, d, row, dt, config, annual))
    activity, conditional, power = map(np.asarray, (activity, conditional, power))
    assert activity.shape == (4273, 6, 6) and conditional.shape == (4273, 6, 6, 9)
    np.testing.assert_allclose(activity.sum(axis=2), 1, atol=1e-12)
    for arr in (activity, conditional):
        assert np.isfinite(arr).all() and (arr >= 0).all() and (arr <= 1).all()
    before = times < previous.STOP_SCHOOL
    np.testing.assert_array_equal(activity[before], payload["prior_activity"][before])
    np.testing.assert_array_equal(conditional[before], payload["prior_conditional_device"][before])
    assert (power[:, 4:] <= payload["prior_group_device_mw"][:, 4:] + 1e-10).all()
    assert np.isfinite(power).all()
    mask = prepared["df"].datetime.isin(times)
    assert pd.DatetimeIndex(prepared["df"].loc[mask, "datetime"]).equals(times)
    improved = curves["FrozenTwin"].copy()
    improved[mask] = power.sum(axis=(1, 2))
    curves["HourlyEventTwin"] = improved
    payload["event_activity"] = activity
    payload["event_conditional_device"] = conditional
    payload["event_group_device_mw"] = power
    current_input = previous.scaled_with_twin(prepared, improved)
    prior_input = previous.scaled_with_twin(prepared, curves["FrozenTwin"])
    fitted = prepared["split"]["scaler_fit_rows"]
    np.testing.assert_array_equal(current_input[:fitted], prior_input[:fitted])
    np.testing.assert_array_equal(current_input[:, :-1], prior_input[:, :-1])
    return prepared, curves, payload, current_input


def original_baselines(prepared):
    from xgboost import XGBRegressor

    baseline = pd.read_csv(BASELINE_RUN / "hourly_predictions.csv", parse_dates=["datetime"])
    test = prepared["test_mask"]
    assert pd.DatetimeIndex(baseline.datetime).equals(prepared["targets"][test])
    np.testing.assert_allclose(baseline.y, prepared["y"][test], rtol=0., atol=1e-6)
    for name in MODELS[:2]:
        ex.strict_1d(baseline[name], name)
    model = XGBRegressor()
    model.load_model(str(BASELINE_RUN / "xgboost_no_twin.json"))
    assert model.n_features_in_ == 24 * 16
    return baseline, model


def summarize(hourly, out):
    windows, clock, daily = [], [], []
    for name, (start, end) in previous.WINDOWS.items():
        frame = hourly.loc[hourly.datetime.between(start, end, inclusive="left")].reset_index(drop=True)
        days, peaks, exclusions = ex.daily_peak_metrics(frame, {key: key for key in MODELS})
        assert not exclusions
        daily.append(days.assign(period=name))
        near = frame.y >= 0.95 * frame.groupby(frame.datetime.dt.date).y.transform("max")
        ordered_peaks = peaks.set_index("model")
        for key in MODELS:
            error = frame[key] - frame.y
            windows.append(dict(period=name, model=key,
                                **ex.point_metrics(frame.y.to_numpy(), frame[key].to_numpy()),
                                **ordered_peaks.loc[key].to_dict(), near_peak_hours=int(near.sum()),
                                near_peak_mae_mw=float(error[near].abs().mean())))
            for label, first, last in (("morning", 6, 9), ("day", 6, 15), ("evening", 18, 23)):
                part = error[frame.datetime.dt.hour.between(first, last)]
                clock.append(dict(period=name, model=key, clock=label, n=len(part),
                                  signed_bias_mw=part.mean(), mae_mw=part.abs().mean()))
    results = pd.DataFrame(windows)
    results.to_csv(out / "metrics_three_models.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(clock).to_csv(out / "clock_errors_three_models.csv", index=False, encoding="utf-8-sig")
    pd.concat(daily).to_csv(out / "daily_peaks_three_models.csv", index=False, encoding="utf-8-sig")
    return results


def twin_diagnostics(hourly, out):
    rows, profile = [], []
    fields = ["y", "raw_v15", "raw_hourly_event"]
    for name, (start, end) in previous.WINDOWS.items():
        data = hourly.loc[hourly.datetime.between(start, end, inclusive="left")]
        means = data.groupby(data.datetime.dt.hour.rename("hour"))[fields].mean()
        profile.append(means.reset_index().assign(period=name))
        for column in fields[1:]:
            rows.append(dict(period=name, n=len(data), curve=column,
                             pearson_r=data.y.corr(data[column]),
                             actual_profile_peak_hour=means.y.idxmax(),
                             twin_profile_peak_hour=means[column].idxmax(),
                             twin_evening_minus_afternoon_mw=means.loc[20, column]-means.loc[14, column],
                             actual_evening_minus_afternoon_mw=means.loc[20, "y"]-means.loc[14, "y"]))
    pd.DataFrame(rows).to_csv(out / "twin_shape_diagnostics.csv", index=False, encoding="utf-8-sig")
    pd.concat(profile).to_csv(out / "twin_hourly_profiles.csv", index=False, encoding="utf-8-sig")
    return pd.DataFrame(rows)


def dry_check():
    inputs = prepare()
    original_baselines(inputs[0])
    # Verify the residential hour dependence on controlled inputs, without looking at test errors.
    p = np.tile([0.1, 0.3, 0.35, 0.1, 0.1, 0.05], (6, 1))
    d = np.full((6, 6, 9), 0.4)
    _, day = hourly_probabilities(pd.Timestamp("2020-04-01 14:00"), "lockdown", p, d)
    _, evening = hourly_probabilities(pd.Timestamp("2020-04-01 20:00"), "lockdown", p, d)
    assert evening[0, 2, 0] > day[0, 2, 0]
    print("分时概率、时间对齐、权重和XGBoost模型检查通过。未计算正式成绩。")
    return inputs


def run_experiment(inputs):
    prepared, curves, payload, event_input = inputs
    baseline, xgb = original_baselines(prepared)
    test = prepared["test_mask"]
    no_twin_input = prepared["models"]["NoTwin"]["scaled"]
    no_twin = previous.predict_lstm(previous.open_checkpoint(prepared, "NoTwin"), no_twin_input, prepared)
    xgb_pred = xgb.predict(previous.flat_window(no_twin_input, test))
    np.testing.assert_allclose(no_twin, baseline.LSTM_NoTwin, rtol=1e-6, atol=1e-3)
    np.testing.assert_allclose(xgb_pred, baseline.XGB_NoTwin, rtol=1e-6, atol=1e-3)
    event = previous.predict_lstm(previous.open_checkpoint(prepared, "EvolvingTwin"), event_input, prepared)
    out = OUTPUT / f"hourly_twin3_{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:6]}"
    out.mkdir(parents=True, exist_ok=False)
    for src in (Path(__file__), Path(previous.__file__), Path(ex.__file__), previous.ENGINE, previous.EVOLVER):
        shutil.copy2(src, out / src.name)
    ex.write_json(out / "protocol.json", dict(
        models=MODELS, clock_rules=CLOCK_RULES,
        clock_rule_fields=["start_hour","end_hour","office_transfer","commercial_transfer",
                           "industrial_transfer","residential_device_intensity"],
        phase_strength=STRENGTH, windows=previous.WINDOWS, sources=previous.SOURCES,
        primary_metric="near_peak_mae_mw", baseline_run=str(BASELINE_RUN),
        scope="Retrospective development replay on previously inspected 2020H1",
        model_role="Only the twin probability tables change versus the previous event LSTM. Existing 24h rolling feature and checkpoints are retained.",
        validation="No event load labels used to fit these coefficients; design informed by published summaries and earlier event diagnostics.",
        comparison_note="Three model-level groups. V15 and new raw twin profiles are physical diagnostics, without a fourth prediction model."
    ))
    np.savez_compressed(out / "probabilities_hourly_6x6x9.npz", **payload)
    previous.export_probability_examples(payload, out)
    hourly = pd.DataFrame(dict(datetime=prepared["targets"][test], y=prepared["y"][test],
                               LSTM_NoTwin=no_twin, XGB_NoTwin=xgb_pred,
                               LSTM_HourlyEventTwin=event))
    hourly["raw_v15"] = curves["EventTwin"][24:][test]
    hourly["raw_hourly_event"] = curves["HourlyEventTwin"][24:][test]
    hourly.to_csv(out / "hourly_predictions.csv", index=False, encoding="utf-8-sig")
    results = summarize(hourly, out)
    diagnostics = twin_diagnostics(hourly, out)
    print(results.loc[results.period.eq("lockdown_primary"), ["model", "mape_pct", "mae_mw", "rmse_mw",
          "near_peak_mae_mw", "peak_mae_mw", "peak_time_mae_hours"]].round(3).to_string(index=False))
    print(diagnostics.loc[diagnostics.period.eq("lockdown_primary")].round(3).to_string(index=False))
    print("输出目录", out)
    return out
