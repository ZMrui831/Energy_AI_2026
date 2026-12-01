"""Commercial/public service profile refinement with frozen V18 weights."""

from datetime import datetime
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import MinMaxScaler

import panama_sector_twin as v18

base, ex = v18.base, v18.ex
OLD = base.OUTPUT / "sector_twin3_20261130_220032_4e09a9"
GROUP = 4
HOURS = 7 * 24
START_CHANGE = base.CLOSURES
FRACTIONS = {"照明": .15, "空调_制冷": .15, "烹饪": .40,
             "热水": .40, "电子设备": .15, "洗衣烘干": .40}
MODELS = ("LSTM_NoTwin", "LSTM_ServiceTwin")
# Keep at least ~80% of the original absolute improvement where practicable.
LIMITS = {"near_peak_mae_mw": .45, "mape_pct": .04, "evening_under_mw": .95}
COLUMNS = ("near_peak_mae_mw", "mape_pct", "peak_mae_mw", "peak_time_mae_hours",
           "evening_under_mw", "rmse_mw")


def activity_weighted_device(p, d):
    return np.einsum("hs,hsd->hd", p, d)


def service_probabilities(timestamps, p, d):
    original = activity_weighted_device(p, d)
    # Row t uses simulated device probabilities for [t-168, t), excluding t.
    reference = pd.DataFrame(original).shift(1).rolling(HOURS, min_periods=HOURS).mean().to_numpy()
    changed = (timestamps >= START_CHANGE) & np.isfinite(reference).all(axis=1)
    new = d.copy()
    for name, share in FRACTIONS.items():
        index = base.DEVICES.index(name)
        new[changed, :, index] = ((1 - share) * d[changed, :, index]
                                   + share * reference[changed, index, None])
    assert np.isfinite(new).all() and (new >= 0).all() and (new <= 1).all()
    np.testing.assert_array_equal(new[~changed], d[~changed])
    return new


def model_inputs(original, raw, checkpoint):
    names = checkpoint["feat_cols"]
    assert names[-1] == "sector_hourly_twin"
    features = original["df"][names[:-1]].assign(sector_hourly_twin=raw).to_numpy()
    n_fit = original["split"]["scaler_fit_rows"]
    scaler = MinMaxScaler().fit(features[:n_fit])
    np.testing.assert_allclose(checkpoint["scF_min"], scaler.min_)
    np.testing.assert_allclose(checkpoint["scF_scale"], scaler.scale_)
    np.testing.assert_allclose(checkpoint["scL_min"], original["sc_l"].min_)
    np.testing.assert_allclose(checkpoint["scL_scale"], original["sc_l"].scale_)
    values = original["models"]["EvolvingTwin"]["scaled"].copy()
    values[:, -1] = scaler.transform(features)[:, -1]
    return values


def prepare():
    original, raw, payload, _, _, audit, _ = v18.prepare()
    timestamps = pd.DatetimeIndex(payload["datetime"])
    p = payload["event_activity"][:, GROUP]
    d = payload["event_conditional_device"][:, GROUP]
    new = service_probabilities(timestamps, p, d)
    power = payload["event_group_device_mw"]
    # All non-commercial groups are kept byte-for-byte. Temperature response,
    # effective device counts and annual scaling are reused from V18.
    dt = base.import_script("service_behavior", base.ENGINE)
    evo = base.import_script("service_annual", base.EVOLVER)
    annual = evo.Evolver(str(base.DATA / "macro_panama.csv")).params_at_year(2019)
    config = dt.DTConfig()
    master = pd.read_csv(base.DATA / "master_dataset.csv", parse_dates=["datetime"],
                         usecols=["datetime", "era5_temperature_2m_toc"])
    weather = master.set_index("datetime").reindex(timestamps).rename(columns={"era5_temperature_2m_toc": "temp"})
    factor = audit.effective_multiplier.iloc[1]
    new_full = payload["event_conditional_device"].copy()
    new_full[:, GROUP] = new
    commerce = np.stack([
        base.expected_load(activity, devices, row, dt, config, annual)[GROUP] * factor
        for activity, devices, row in zip(payload["event_activity"], new_full, weather.itertuples())
    ])
    before = timestamps < START_CHANGE
    np.testing.assert_allclose(commerce[before], power[before, GROUP], atol=1e-8)
    corrected_power = power.copy()
    corrected_power[:, GROUP] = commerce
    candidate = raw.copy()
    mask = original["df"].datetime.isin(timestamps)
    assert pd.DatetimeIndex(original["df"].loc[mask,"datetime"]).equals(timestamps)
    candidate[mask] = corrected_power.sum(axis=(1, 2))
    # No future simulation may alter an earlier probability.
    pivot = timestamps.searchsorted(pd.Timestamp("2020-04-10"))
    perturbed = d.copy()
    perturbed[pivot + 1:] *= .5
    np.testing.assert_array_equal(new[:pivot + 1], service_probabilities(timestamps, p, perturbed)[:pivot + 1])
    checkpoint = torch.load(OLD / "models/EvolvingTwin.pth", map_location="cpu", weights_only=True)
    old_values = model_inputs(original, raw, checkpoint)
    new_values = model_inputs(original, candidate, checkpoint)
    n = original["split"]["scaler_fit_rows"]
    np.testing.assert_array_equal(old_values[:n], new_values[:n])
    np.testing.assert_array_equal(old_values[:, :-1], new_values[:, :-1])
    saved = pd.read_csv(OLD / "hourly_predictions.csv", parse_dates=["datetime"])
    test = original["test_mask"]
    assert pd.DatetimeIndex(saved.datetime).equals(original["targets"][test])
    np.testing.assert_allclose(saved.y, original["y"][test], rtol=0., atol=1e-6)
    np.testing.assert_allclose(saved.raw_hourly_event, raw[24:][test], rtol=1e-8, atol=1e-6)
    payload.update(commercial_device_v18=d, commercial_device_revised=new,
                   commercial_power_v18=power[:, GROUP], commercial_power_revised=commerce,
                   event_conditional_device=new_full, event_group_device_mw=corrected_power)
    print("18号输入复算一致。分时概率、训练输入一致性和未来数据扰动检查通过。")
    return original, checkpoint, saved, old_values, new_values, candidate, payload


def metrics(frame, key):
    point = ex.point_metrics(frame.y.to_numpy(), frame[key].to_numpy())
    _, peak, exclusions = ex.daily_peak_metrics(frame, {key:key})
    assert not exclusions
    near = frame.y >= .95 * frame.groupby(frame.datetime.dt.date).y.transform("max")
    evening = frame.datetime.dt.hour.between(18, 23)
    error = frame[key] - frame.y
    return dict(**point, complete_days=int(peak.iloc[0].complete_days),
                near_peak_mae_mw=float(error[near].abs().mean()),
                peak_mae_mw=float(peak.iloc[0].peak_mae_mw),
                peak_time_mae_hours=float(peak.iloc[0].peak_time_mae_hours),
                evening_under_mw=float(-error[evening].mean()))


def evaluate(hourly, out):
    records, decisions, profile_rows = [], [], []
    for phase, (start, end) in base.WINDOWS.items():
        sub = hourly.loc[hourly.datetime.between(start, end, inclusive="left")].reset_index(drop=True)
        refs = {name:metrics(sub, name) for name in (*MODELS, "V18_reference")}
        records.extend(dict(period=phase, model=key, **refs[key]) for key in MODELS)
        profile = sub.groupby(sub.datetime.dt.hour.rename("hour"))[["y","raw_v18","raw_service"]].mean()
        profile_rows.append(profile.reset_index().assign(period=phase))
        if phase == "lockdown_primary":
            gap = profile.loc[20] - profile.loc[14]
            for key, tol in LIMITS.items():
                old, new = refs["V18_reference"][key], refs["LSTM_ServiceTwin"][key]
                if key == "evening_under_mw":
                    old, new = abs(old), abs(new)
                decisions.append(dict(check=key, v18=old, revised=new, tolerance=tol, passed=new <= old + tol))
            a, b = abs(gap.raw_v18-gap.y), abs(gap.raw_service-gap.y)
            decisions.append(dict(check="20h_minus_14h_absolute_gap_error",v18=a,revised=b,tolerance=0,passed=b<a))
            decisions.append(dict(check="peak_hour_distance_from_actual",v18=abs(profile.raw_v18.idxmax()-profile.y.idxmax()),
                                  revised=abs(profile.raw_service.idxmax()-profile.y.idxmax()),tolerance=0,
                                  passed=abs(profile.raw_service.idxmax()-profile.y.idxmax()) <= abs(profile.raw_v18.idxmax()-profile.y.idxmax())))
    result, decision = pd.DataFrame(records), pd.DataFrame(decisions)
    result.to_csv(out / "metrics_two_models.csv", index=False, encoding="utf-8-sig")
    decision.to_csv(out / "v18_regression_check.csv", index=False, encoding="utf-8-sig")
    pd.concat(profile_rows).to_csv(out / "mean_profiles.csv", index=False, encoding="utf-8-sig")
    return result, decision


def run_experiment(inputs):
    original, ck, saved, old_inputs, new_inputs, candidate, payload = inputs
    model = ex.QLSTM(ck["input_size"], ck["hidden"], ck["layers"])
    model.load_state_dict(ck["state_dict"])
    model.eval()
    old = base.predict_lstm(model, old_inputs, original)
    np.testing.assert_allclose(old, saved.LSTM_HourlyEventTwin, rtol=1e-6, atol=1e-3)
    revised = base.predict_lstm(model, new_inputs, original)
    test = original["test_mask"]
    hourly = pd.DataFrame(dict(datetime=saved.datetime,y=saved.y,LSTM_NoTwin=saved.LSTM_NoTwin,
                               LSTM_ServiceTwin=revised,V18_reference=old,raw_v18=saved.raw_hourly_event,
                               raw_service=candidate[24:][test]))
    out = base.OUTPUT / f"service_twin2_{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:6]}"
    out.mkdir(parents=True, exist_ok=False)
    hourly.to_csv(out / "hourly_predictions.csv", index=False, encoding="utf-8-sig")
    np.savez_compressed(out / "probabilities_hourly_6x6x9.npz", **payload)
    ex.write_json(out / "protocol.json", dict(
        old_run=str(OLD), checkpoint_sha256=ex.sha256(OLD / "models/EvolvingTwin.pth"),
        commercial_fractions=FRACTIONS, trailing_simulated_hours=HOURS,
        event_start=str(START_CHANGE), acceptance_tolerances=LIMITS,
        scope="Previously inspected 2020H1 historical replay; no independent prospective validation.",
        provenance="Fractions are fixed engineering assumptions. No fitting to event targets. The V18 model and scaler are frozen."
    ))
    result, decision = evaluate(hourly, out)
    print(result.loc[result.period.eq("lockdown_primary"), ["model",*COLUMNS]].round(3).to_string(index=False))
    print(decision.round(3).to_string(index=False))
    print("接受检查全部通过：", bool(decision.passed.all()))
    print("输出目录", out)
    return out
