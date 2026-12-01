"""Replay with bounded adaptation of the hourly 6×6×9 probability model."""

from datetime import datetime
from pathlib import Path
from uuid import uuid4
import copy
import shutil

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

import panama_hourly_twin_2020h1 as v16

base = v16.previous
ex = v16.ex
LEVELS = (0., .5, 1., 1.5, 2.)
LOOKBACK = 7
MIN_DAYS = 3
PRIOR_PENALTY_MW2 = 100.


def centered_days(values):
    return values - values.mean(axis=1, keepdims=True)


def identify_shape_scale(prepared, raw):
    frame = pd.DataFrame(dict(datetime=prepared["df"].datetime,
                              y=prepared["df"].load, raw=raw))
    frame = frame.loc[frame.datetime <= prepared["cfg"]["train_end"]].copy()
    frame["day"] = frame.datetime.dt.normalize()
    full = frame.groupby("day").day.transform("size") == 24
    pairs = frame.loc[full, ["y", "raw"]].to_numpy().reshape(-1, 24, 2)
    y, t = centered_days(pairs[:, :, 0]), centered_days(pairs[:, :, 1])
    scale = float((t * y).sum() / (t * t).sum())
    assert np.isfinite(scale) and scale > 0
    return scale


def mix(low_p, low_d, high_p, high_d, weight):
    """Interpolate joint probabilities and recover conditional device probabilities."""
    weight = np.asarray(weight)[..., None, None]
    p = low_p + weight * (high_p - low_p)
    low_joint = low_p[..., None] * low_d
    high_joint = high_p[..., None] * high_d
    joint = low_joint + weight[..., None] * (high_joint - low_joint)
    d = np.divide(joint, p[..., None], out=low_d.copy(), where=p[..., None] > 0)
    return p, np.clip(d, 0., 1.)


def replay_levels(timestamps, y, candidate_curves, scale):
    """Freeze adjustments at each midnight using only earlier complete days."""
    date = timestamps.normalize()
    selected = np.ones(len(y))
    rows = []
    for day in date.unique():
        phase = base.phase_at(day)
        if day < base.STOP_SCHOOL:
            continue
        history = date.unique()[(date.unique() < day) &
                                (date.unique() >= max(base.STOP_SCHOOL, day - pd.Timedelta(days=LOOKBACK)))]
        chunks = [np.flatnonzero(date == d) for d in history]
        chunks = [idx for idx in chunks if len(idx) == 24]
        level_day, level_evening = 1., 1.
        if len(chunks) >= MIN_DAYS:
            idx = np.stack(chunks)
            history_hour = timestamps.hour.to_numpy()[idx]
            dusk = evening_weight(history_hour)
            actual = centered_days(y[idx])
            options = []
            for day_level in LEVELS:
                for evening_level in LEVELS:
                    level = (1 - dusk) * day_level + dusk * evening_level
                    ordinary, event, strong = (candidate_curves[k][idx] for k in (0., 1., 2.))
                    modeled = (ordinary + np.minimum(level, 1) * (event - ordinary)
                               + np.maximum(level - 1, 0) * (strong - event))
                    err = actual - scale * centered_days(modeled)
                    penalty = PRIOR_PENALTY_MW2 * ((day_level - 1.)**2 + (evening_level - 1.)**2)
                    options.append((float(np.mean(err**2)) + penalty, day_level, evening_level))
            _, level_day, level_evening = min(options)
        here = date == day
        dusk = evening_weight(timestamps.hour.to_numpy()[here])
        selected[here] = (1 - dusk) * level_day + dusk * level_evening
        rows.append(dict(date=str(day.date()), phase=phase, historical_days=len(chunks),
                         last_observed=str(timestamps[chunks[-1][-1]]) if chunks else None,
                         daytime_level=level_day, evening_level=level_evening))
    return selected, pd.DataFrame(rows)


def evening_weight(hours):
    return np.minimum(np.clip((hours - 15) / 3, 0, 1), np.clip((24 - hours) / 2, 0, 1))


def prepare():
    prepared, curves, payload, _ = v16.prepare()
    v16.original_baselines(prepared)
    timestamps = pd.DatetimeIndex(payload["datetime"])
    strong_p, strong_d = zip(*[
        v16.hourly_probabilities(ts, phase, p, d)
        for ts, phase, p, d in zip(timestamps, payload["phase"], payload["event_activity"],
                                   payload["event_conditional_device"])
    ])
    strong_p, strong_d = np.stack(strong_p), np.stack(strong_d)
    ordinary = payload["prior_activity"], payload["prior_conditional_device"]
    event = payload["event_activity"], payload["event_conditional_device"]
    strong = strong_p, strong_d
    # This function returns probability tables, with levels 0, 1 and 2 denoting
    # no policy response, the v16 response and two applications of its probability rules.
    def tables(level):
        level = np.broadcast_to(level, (len(timestamps),))
        a = mix(*ordinary, *event, np.minimum(level, 1))
        return mix(*a, *strong, np.maximum(level - 1, 0))

    dt = base.import_script("adaptive_behavior", base.ENGINE)
    evo = base.import_script("adaptive_annual", base.EVOLVER)
    annual = evo.Evolver(str(base.DATA / "macro_panama.csv")).params_at_year(2019)
    config = dt.DTConfig()
    temp = pd.read_csv(base.DATA / "master_dataset.csv", parse_dates=["datetime"],
                       usecols=["datetime", "era5_temperature_2m_toc"]).set_index("datetime")
    weather = list(temp.reindex(timestamps).rename(columns={"era5_temperature_2m_toc": "temp"}).itertuples())

    def contributions(p, d):
        return np.stack([base.expected_load(pi, di, row, dt, config, annual)
                         for pi, di, row in zip(p, d, weather)])

    # p and p·d are linear between adjacent candidates, so endpoint power interpolates exactly.
    mask = prepared["df"].datetime.isin(timestamps)
    y = prepared["df"].loc[mask, "load"].to_numpy(float)
    ordinary_curve = curves["FrozenTwin"][mask]
    event_curve = curves["HourlyEventTwin"][mask]
    strong_curve = contributions(*strong).sum(axis=(1, 2))
    candidates = {k: (ordinary_curve + k * (event_curve - ordinary_curve) if k <= 1 else
                      event_curve + (k - 1) * (strong_curve - event_curve)) for k in LEVELS}
    scale = identify_shape_scale(prepared, curves["OriginalTwin"])
    levels, timeline = replay_levels(timestamps, y, candidates, scale)
    # A future block, including the first changed observation, cannot affect the
    # adjustment chosen before the next midnight.
    cut = int(np.flatnonzero(timestamps == pd.Timestamp("2020-04-10"))[0])
    changed = y.copy()
    changed[cut:] *= 1.5
    alt, _ = replay_levels(timestamps, changed, candidates, scale)
    np.testing.assert_array_equal(levels[:cut + 24], alt[:cut + 24])
    activity, devices = tables(levels)
    power = contributions(activity, devices)
    np.testing.assert_allclose(activity.sum(axis=2), 1, atol=1e-12)
    assert np.isfinite(devices).all() and (devices >= 0).all() and (devices <= 1).all()
    assert (activity >= 0).all()
    raw = curves["FrozenTwin"].copy()
    raw[mask] = power.sum(axis=(1, 2))
    payload.update(event_activity=activity, event_conditional_device=devices,
                   event_group_device_mw=power, adaptation_level=levels)
    return prepared, curves, payload, raw, timeline, scale


def run_experiment(inputs):
    original, curves, payload, raw, timeline, scale = inputs
    baseline, xgb = v16.original_baselines(original)
    out = base.OUTPUT / f"adaptive_hourly3_{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:6]}"
    (out / "models").mkdir(parents=True)
    for src in (Path(__file__), Path(v16.__file__), Path(base.__file__), Path(ex.__file__), base.ENGINE, base.EVOLVER):
        shutil.copy2(src, out / src.name)
    cfg = original["cfg"]
    ex.write_json(out / "protocol.json", dict(
        models=v16.MODELS, split=original["split"], config=cfg, shape_scale=scale,
        level_grid=LEVELS, lookback_complete_days=LOOKBACK, minimum_days=MIN_DAYS,
        penalty_mw2=PRIOR_PENALTY_MW2, source_urls=base.SOURCES,
        prior="v16, with zero-event and stronger-response bounds",
        update="Each local midnight uses only preceding complete days. Observed total load calibrates response intensity and does not identify actual group composition.",
        feature="One raw hourly twin channel replaces the former 24-hour rolling-average channel; past 24 rows only; fixed 30-epoch retraining.",
        evaluation="Previously inspected 2020H1 development replay; no independent prospective validation.",
        primary="Same lockdown_primary window and near_peak_mae_mw as V16."
    ))
    timeline.to_csv(out / "daily_adaptation.csv", index=False, encoding="utf-8-sig")
    np.savez_compressed(out / "probabilities_hourly_6x6x9.npz", **payload)
    base.export_probability_examples(payload, out)
    prepared = copy.copy(original)
    prepared["split"] = dict(original["split"], dt24="replaced by raw hourly twin")
    prepared["models"] = original["models"].copy()
    info = original["models"]["EvolvingTwin"]
    n = original["split"]["scaler_fit_rows"]
    feature = raw.reshape(-1, 1)
    scaler = MinMaxScaler().fit(feature[:n])
    values = info["scaled"].copy()
    values[:, -1] = scaler.transform(feature)[:, 0]
    # Build the full feature scaler to keep the checkpoint metadata correct.
    names = [*info["feat_cols"][:-1], "hourly_twin"]
    f = original["df"][names[:-1]].assign(hourly_twin=raw)
    full_scaler = MinMaxScaler().fit(f.iloc[:n].to_numpy())
    prepared["models"]["EvolvingTwin"] = dict(scaled=values, sc_f=full_scaler, feat_cols=names)
    test = original["test_mask"]
    raw_input = original["models"]["NoTwin"]["scaled"]
    no_twin = base.predict_lstm(base.open_checkpoint(original, "NoTwin"), raw_input, original)
    xgb_pred = xgb.predict(base.flat_window(raw_input, test))
    np.testing.assert_allclose(no_twin, baseline.LSTM_NoTwin, rtol=1e-6, atol=1e-3)
    np.testing.assert_allclose(xgb_pred, baseline.XGB_NoTwin, rtol=1e-6, atol=1e-3)
    q, losses = ex.train_and_predict("EvolvingTwin", prepared, out)
    pd.DataFrame(losses).to_csv(out / "training_losses.csv", index=False)
    hourly = pd.DataFrame(dict(datetime=original["targets"][test], y=original["y"][test],
                              LSTM_NoTwin=no_twin, XGB_NoTwin=xgb_pred, LSTM_HourlyEventTwin=q[:, 1],
                              raw_v15=curves["EventTwin"][24:][test],
                              raw_hourly_event=raw[24:][test]))
    hourly["raw_v16"] = curves["HourlyEventTwin"][24:][test]
    hourly.to_csv(out / "hourly_predictions.csv", index=False, encoding="utf-8-sig")
    results = v16.summarize(hourly, out)
    diagnostics = v16.twin_diagnostics(hourly, out)
    print(results.loc[results.period.eq("lockdown_primary"),
          ["model", "mape_pct", "near_peak_mae_mw", "peak_mae_mw", "peak_time_mae_hours"]].round(3).to_string(index=False))
    print(diagnostics.loc[diagnostics.period.eq("lockdown_primary")].round(3).to_string(index=False))
    print("输出目录", out)
    return out
