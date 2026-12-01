"""Sector-anchored 6×6×9 twin and three-model historical replay."""

from datetime import datetime
from pathlib import Path
from uuid import uuid4
import copy
import shutil

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

import panama_adaptive_twin as adaptive

v16 = adaptive.v16
base = adaptive.base
ex = adaptive.ex
SECTOR_SOURCE = "https://wecpanama.org/wp-content/uploads/2017/12/plan-energetico-nacional-edicion-ira-julio-2016.pdf#page=82"
SECTORS = ("residential", "commercial_public_other", "industrial")
SECTOR_GWH = np.array([2528.3, 3372.2 + 1456.8, 465.2])
GROUP_SECTOR = np.array([0, 0, 0, 0, 1, 2])
COMMERCIAL_SHARE = 3372.2 / (3372.2 + 1456.8)


def reweight(parts, factors):
    return parts * factors[GROUP_SECTOR, None]


def build_history(frame, dt, annual, config):
    from functools import lru_cache

    behavior = dt.BehaviorStateMachine()
    weather = dt.WeatherResponse()
    trans = np.array([[behavior.STATE_DEVICE_PROBS[s][d] for d in base.DEVICES] for s in base.STATES])
    rated = np.array([config.device_power[d] for d in base.DEVICES])

    @lru_cache(maxsize=25000)
    def profile(hour, weekend, holiday, school, temp):
        p = [behavior.get_state_probs(g, hour, weekend, temp, holiday,
                                     school_in_session=school, hour_shift=config.hour_shift) for g in base.COHORTS]
        return np.array([[row[s] for s in base.STATES] for row in p]) @ trans

    @lru_cache(maxsize=8000)
    def load_at(year, hour, weekend, holiday, school, temp):
        params = annual.params_at_year(year)
        group = np.array([params["ratios"][g] for g in base.COHORTS]) * 550000 * params["pop_mult"]
        response = np.ones(9)
        response[1] = weather.ac_cooling_penetration(temp, config) * params["ac_pen"] / config.ac_max_penetration
        response[2] = weather.ac_heating_penetration(temp, config) * params["ac_pen"] / config.ac_max_penetration
        return profile(hour, weekend, holiday, school, temp) * response * rated * group[:, None] / 1e6

    return np.stack([
        load_at(r.Index.year, r.Index.hour, r.Index.dayofweek >= 5, bool(r.holiday), bool(r.school), float(r.temp))
        for r in frame.itertuples()
    ])


def prepare():
    original, curves, payload, _ = v16.prepare()
    v16.original_baselines(original)
    dt = base.import_script("sector_behavior", base.ENGINE)
    evo = base.import_script("sector_annual", base.EVOLVER)
    annual = evo.Evolver(str(base.DATA / "macro_panama.csv"))
    config = dt.DTConfig()
    columns = ["datetime", "era5_temperature_2m_toc", "holiday", "school"]
    master = pd.read_csv(base.DATA / "master_dataset.csv", parse_dates=["datetime"], usecols=columns)
    weather = master.set_index("datetime").reindex(original["df"].datetime)
    weather = weather.rename(columns={"era5_temperature_2m_toc": "temp"})
    assert np.isfinite(weather.to_numpy()).all()
    history = weather.loc[weather.index < "2020-01-01"]
    historical_components = build_history(history, dt, annual, config)
    np.testing.assert_allclose(historical_components.sum(axis=(1, 2)),
                               curves["OriginalTwin"][:len(history)], rtol=1e-8, atol=1e-6)
    sample = history.index <= pd.Timestamp(original["cfg"]["train_end"])
    group_means = historical_components[sample].sum(axis=2).mean(axis=0)
    sector_means = np.bincount(GROUP_SECTOR, weights=group_means)
    prior_shares = SECTOR_GWH / SECTOR_GWH.sum()
    factors = prior_shares * sector_means.sum() / sector_means
    audit = pd.DataFrame(dict(sector=SECTORS, source_gwh_2014=SECTOR_GWH,
                              original_training_share=sector_means / sector_means.sum(),
                              anchored_training_share=prior_shares, effective_multiplier=factors))
    historical_raw = reweight(historical_components, factors).sum(axis=(1, 2))
    timestamps = pd.DatetimeIndex(payload["datetime"])
    p0, d0 = payload["prior_activity"], payload["prior_conditional_device"]
    p1, d1 = payload["event_activity"], payload["event_conditional_device"]
    p2, d2 = map(np.stack, zip(*[
        v16.hourly_probabilities(ts, phase, p, d)
        for ts, phase, p, d in zip(timestamps, payload["phase"], p1, d1)
    ]))
    rows = list(weather.reindex(timestamps).itertuples())
    annual_2019 = annual.params_at_year(2019)

    def table_at(level):
        level = np.broadcast_to(level, (len(timestamps),))
        p, d = adaptive.mix(p0, d0, p1, d1, np.minimum(level, 1.))
        p, d = adaptive.mix(p, d, p2, d2, np.maximum(level - 1., 0.))
        # Commercial/public is one model group. The old commercial profile proxies
        # the blended baseline and only the commercial fraction responds to closures.
        p[:, 4:5], d[:, 4:5] = adaptive.mix(p0[:, 4:5], d0[:, 4:5], p[:, 4:5], d[:, 4:5],
                                           COMMERCIAL_SHARE)
        return p, d

    def components(p, d):
        return reweight(np.stack([
            base.expected_load(pi, di, row, dt, config, annual_2019)
            for pi, di, row in zip(p, d, rows)
        ]), factors)

    endpoints = {k: components(*table_at(k)).sum(axis=(1, 2)) for k in (0., 1., 2.)}
    normal = np.concatenate([historical_raw, endpoints[0.]])
    scale = adaptive.identify_shape_scale(original, normal)
    y = original["df"].load.to_numpy(float)[len(history):]
    levels, timeline = adaptive.replay_levels(timestamps, y, endpoints, scale)
    cut = np.flatnonzero(timestamps == pd.Timestamp("2020-04-10"))[0]
    changed = y.copy()
    changed[cut:] *= 1.5
    perturbed, _ = adaptive.replay_levels(timestamps, changed, endpoints, scale)
    np.testing.assert_array_equal(perturbed[:cut + 24], levels[:cut + 24])
    p, d = table_at(levels)
    np.testing.assert_allclose(p.sum(axis=2), 1., atol=1e-12)
    assert (p >= 0).all() and (p <= 1).all() and (d >= 0).all() and (d <= 1).all()
    part = components(p, d)
    updated = part.sum(axis=(1, 2))
    before = timestamps < base.STOP_SCHOOL
    np.testing.assert_allclose(updated[before], endpoints[0.][before], atol=1e-9)
    payload.update(prior_group_device_mw=components(p0, d0), event_activity=p,
                   event_conditional_device=d, event_group_device_mw=part, adaptation_level=levels)
    raw = np.concatenate([historical_raw, updated])
    assert raw.shape == original["df"].load.shape and np.isfinite(raw).all()
    print(audit.round(4).to_string(index=False))
    print("核对通过：原构成复算、概率范围、真实时间未错位、未来实测扰动检查。")
    return original, raw, payload, timeline, scale, audit, endpoints[0.]


def run_experiment(inputs):
    original, raw, payload, timeline, scale, audit, normal = inputs
    saved, xgb = v16.original_baselines(original)
    out = base.OUTPUT / f"sector_twin3_{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:6]}"
    (out / "models").mkdir(parents=True)
    for src in (Path(__file__), Path(adaptive.__file__), Path(v16.__file__), Path(base.__file__),
                Path(ex.__file__), base.ENGINE, base.EVOLVER):
        shutil.copy2(src, out / src.name)
    ex.write_json(out / "protocol.json", dict(
        config=original["cfg"], windows=base.WINDOWS, sector_source=SECTOR_SOURCE,
        sector_labels=SECTORS, sector_gwh_2014=SECTOR_GWH.tolist(),
        commercial_share_of_group=COMMERCIAL_SHARE, level_grid=adaptive.LEVELS,
        lookback_complete_days=adaptive.LOOKBACK, shape_scale=scale,
        scope="Retrospective replay on previously inspected 2020H1. 2014 sales shares exclude network losses and are structural priors, not 2020 hourly ground truth.",
        primary_metric="near_peak_mae_mw", baseline_run=str(v16.BASELINE_RUN),
        changes="Scale sector effective device counts/power on training only, blend the public/noncommercial portion toward its regular profile and replay the same lagged 7-day adaptation. One hourly twin feature."
    ))
    audit.to_csv(out / "sector_calibration.csv", index=False, encoding="utf-8-sig")
    timeline.to_csv(out / "daily_adaptation.csv", index=False, encoding="utf-8-sig")
    np.savez_compressed(out / "probabilities_hourly_6x6x9.npz", **payload)
    base.export_probability_examples(payload, out)
    cfg = copy.copy(original)
    cfg["models"] = original["models"].copy()
    cfg["split"] = dict(original["split"], dt24="replaced by sector-anchored hourly twin")
    info = original["models"]["EvolvingTwin"]
    names = [*info["feat_cols"][:-1], "sector_hourly_twin"]
    frame = original["df"][names[:-1]].assign(sector_hourly_twin=raw).to_numpy()
    n = original["split"]["scaler_fit_rows"]
    scaler = MinMaxScaler().fit(frame[:n])
    scaled = info["scaled"].copy()
    scaled[:, -1] = scaler.transform(frame)[:, -1]
    cfg["models"]["EvolvingTwin"] = dict(scaled=scaled, sc_f=scaler, feat_cols=names)
    test = original["test_mask"]
    regular = original["models"]["NoTwin"]["scaled"]
    no_twin = base.predict_lstm(base.open_checkpoint(original, "NoTwin"), regular, original)
    xgb_pred = xgb.predict(base.flat_window(regular, test))
    np.testing.assert_allclose(no_twin, saved.LSTM_NoTwin, rtol=1e-6, atol=1e-3)
    np.testing.assert_allclose(xgb_pred, saved.XGB_NoTwin, rtol=1e-6, atol=1e-3)
    q, losses = ex.train_and_predict("EvolvingTwin", cfg, out)
    pd.DataFrame(losses).to_csv(out / "training_losses.csv", index=False)
    timestamps = original["targets"][test]
    hourly = pd.DataFrame(dict(datetime=timestamps, y=original["y"][test], LSTM_NoTwin=no_twin,
                              XGB_NoTwin=xgb_pred, LSTM_HourlyEventTwin=q[:, 1],
                              raw_v15=normal, raw_hourly_event=raw[24:][test]))
    hourly = hourly.rename(columns={"raw_v15":"raw_sector_no_event"})
    assert len(normal) == len(hourly)
    hourly.to_csv(out / "hourly_predictions.csv", index=False, encoding="utf-8-sig")
    results = v16.summarize(hourly, out)
    diag = v16.twin_diagnostics(hourly.rename(columns={"raw_sector_no_event":"raw_v15"}), out)
    diag = diag.replace({"raw_v15": "raw_sector_no_event", "raw_hourly_event": "raw_sector_event"})
    diag.to_csv(out / "twin_shape_diagnostics.csv", index=False, encoding="utf-8-sig")
    profile_path = out / "twin_hourly_profiles.csv"
    pd.read_csv(profile_path).rename(columns={"raw_v15":"raw_sector_no_event",
                                            "raw_hourly_event":"raw_sector_event"}).to_csv(
        profile_path, index=False, encoding="utf-8-sig")
    print(results.loc[results.period.eq("lockdown_primary"),
          ["model","mape_pct","near_peak_mae_mw","peak_mae_mw","peak_time_mae_hours"]].round(3).to_string(index=False))
    print(diag.loc[diag.period.eq("lockdown_primary")].round(3).to_string(index=False))
    print("输出目录", out)
    return out
