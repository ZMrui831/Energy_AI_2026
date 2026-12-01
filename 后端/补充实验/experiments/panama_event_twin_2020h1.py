"""Historical Panama event replay. run_experiment() starts model comparisons."""

import importlib.util
import os
from pathlib import Path
import shutil
from datetime import datetime
from uuid import uuid4

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

import scenario_2020h1_experiment as ex

EXPERIMENTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXPERIMENTS_DIR.parents[2]
ROOT = PROJECT_ROOT / "data" / "frozen"
V5 = PROJECT_ROOT
DATA = PROJECT_ROOT / "data"
REFERENCE = ROOT / "audit_scenario" / "2020H1_scenario_20261129_093735_d6e971"
OUTPUT = ROOT / "audit_event_twin_6x6x9"
ENGINE = EXPERIMENTS_DIR / "dt_engine.py"
EVOLVER = EXPERIMENTS_DIR / "s3_1_evolver.py"
STOP_SCHOOL = pd.Timestamp("2020-03-12")
CURFEW = pd.Timestamp("2020-03-18 21:00")
CLOSURES = pd.Timestamp("2020-03-21")
LOCKDOWN = pd.Timestamp("2020-03-25 06:00")  # 05:01 policy start, first full clock hour
REOPEN_1 = pd.Timestamp("2020-05-13")
REOPEN_2 = pd.Timestamp("2020-06-01")
END = pd.Timestamp("2020-06-27 00:00")
COHORTS = ("上班族", "学生", "老年人", "居家办公", "商业服务", "工业人口")
STATES = ("睡眠", "外出工作", "居家活动", "烹饪", "休闲娱乐", "工业生产")
DEVICES = ("照明", "空调_制冷", "空调_制热", "冰箱", "烹饪", "热水", "电子设备", "洗衣烘干", "工业设备")
SOURCES = {
    "school": "https://www.minsa.gob.pa/noticia/comunicado-ndeg-4",
    "curfew": "https://www.minsa.gob.pa/sites/default/files/publicacion-general/decreto_ejecutivo_490_de_17_de_marzo_de_2020.pdf",
    "closures": "https://www.gacetaoficial.gob.pa/storage/gacetas/2020/04/29007_A/GacetaNo_29007a_20200421.pdf",
    "lockdown": "https://www.minsa.gob.pa/node/14492",
    "reopen_1": "https://www.minsa.gob.pa/noticia/este-13-de-mayo-comienza-la-nueva-normalidad",
    "reopen_2": "https://minsa.gob.pa/node/15044",
    "load_shape_context_only": "https://www.etesa.com.pa/es/noticias/comportamiento-la-demanda-durante-el-covid-19-mar",
    "sector_context_only": "https://asep.gob.pa/acciones-de-asep-durante-covid-19-en-materia-energetica/",
}

# Fractions of affected activity-state mass, not changes in total power.
# Each row: office away, commercial away, industrial production, residence device uplift.
PHASE = {
    "normal": (0.00, 0.00, 0.00, 0.00),
    "curfew": (0.15, 0.20, 0.10, 0.25),
    "closures": (0.40, 0.60, 0.25, 0.65),
    "lockdown": (0.65, 0.75, 0.40, 1.00),
    "reopen_1": (0.55, 0.65, 0.33, 0.80),
    "reopen_2": (0.40, 0.50, 0.22, 0.60),
}
HOME_WEIGHTS_DAY = (0.70, 0.15, 0.15)
HOME_WEIGHTS_EVENING = (0.50, 0.20, 0.30)
HOME_DEVICE_UPLIFT = {0: 0.12, 1: 0.15, 4: 0.15, 6: 0.15}
WINDOWS = {
    "lockdown_primary": ("2020-03-26", "2020-05-13"),
    "before_intervention": ("2020-01-01", "2020-03-12"),
    "transition": ("2020-03-12", "2020-03-26"),
    "reopening": ("2020-05-13", "2020-06-27"),
    "all_complete_2020H1": ("2020-01-01", "2020-06-27"),
}


def import_script(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def phase_at(ts):
    for start, name in ((REOPEN_2, "reopen_2"), (REOPEN_1, "reopen_1"),
                        (LOCKDOWN, "lockdown"), (CLOSURES, "closures"), (CURFEW, "curfew")):
        if ts >= start:
            return name
    return "normal"


def probability_tables(row, dt, config, *, event):
    ts = row.datetime
    phase = phase_at(ts) if event else "normal"
    school_stopped = event and ts >= STOP_SCHOOL
    # Keep the pre-existing school calendar for comparison; the event branch overrides attendance.
    behavior = dt.BehaviorStateMachine()
    activities = [
        behavior.get_state_probs(
            group, ts.hour, ts.dayofweek >= 5, float(row.temp),
            bool(row.holiday), school_in_session=bool(row.school),
            hour_shift=config.hour_shift)
        for group in COHORTS
    ]
    probs = np.array([[values[state] for state in STATES] for values in activities])
    baseline_devices = np.array([[behavior.STATE_DEVICE_PROBS[s][d] for d in DEVICES] for s in STATES])
    devices = np.broadcast_to(baseline_devices, (6, 6, 9)).copy()
    office, commercial, industry, uplift = PHASE[phase]
    weights = HOME_WEIGHTS_DAY if ts.hour < 17 else HOME_WEIGHTS_EVENING
    for group, fraction in ((0, office), (1, 0.90 if school_stopped else 0.0), (3, 0.35 * office)):
        moved = probs[group, 1] * fraction
        probs[group, 1] -= moved
        probs[group, 2:5] += moved * np.asarray(weights)

    # "Sleep" represents a quiet/off-shift proxy for the existing commercial and industrial categories.
    for group, state, fraction in ((4, 1, commercial), (5, 5, industry)):
        moved = probs[group, state] * fraction
        quiet = probs[group, 0]
        if moved > 0:
            # Closed premises retain at most a quarter of the active-state device probability.
            # Mix this low-activity subgroup with the already inactive part of the cohort.
            idle_devices = 0.25 * devices[group, state]
            devices[group, 0] = (quiet * devices[group, 0] + moved * idle_devices) / (quiet + moved)
        probs[group, state] -= moved
        probs[group, 0] += moved
    # Additional intensity changes apply only to affected states/devices, preserving baseline zeros.
    for device, increment in HOME_DEVICE_UPLIFT.items():
        devices[:4, 2:5, device] *= 1.0 + uplift * increment
    devices[4, :, [0, 1, 6]] *= 1.0 - 0.20 * commercial
    devices[5, 5, 8] *= 1.0 - 0.15 * industry
    return probs, np.clip(devices, 0., 1.), phase


def expected_load(probs, devices, row, dt, config, annual):
    weights = (annual["pop_mult"] * 550000 *
               np.array([annual["ratios"][group] for group in COHORTS]))
    weather = dt.WeatherResponse()
    response = np.ones(len(DEVICES))
    normalizer = annual["ac_pen"] / config.ac_max_penetration
    response[1] = weather.ac_cooling_penetration(float(row.temp), config) * normalizer
    response[2] = weather.ac_heating_penetration(float(row.temp), config) * normalizer
    rated = np.array([config.device_power[device] for device in DEVICES])
    result = np.einsum("gs,gsd->gd", probs, devices) * response * rated * weights[:, None] / 1e6
    return result


def prepare():
    cfg = ex.default_config()
    prepared = ex.prepare_data(cfg)
    dt = import_script("v5_behavior", ENGINE)
    evolver = import_script("v5_annual", EVOLVER)
    macro = DATA / "macro_panama.csv"
    annual = evolver.Evolver(str(macro))
    last_pre_event = annual.params_at_year(2019)
    config = dt.DTConfig()
    source = pd.read_csv(DATA / "master_dataset.csv", parse_dates=["datetime"],
                         usecols=["datetime", "era5_temperature_2m_toc", "school", "holiday"])
    weather = source.set_index("datetime").reindex(prepared["df"].datetime).reset_index()
    weather = weather.rename(columns={"era5_temperature_2m_toc": "temp"})
    assert weather.datetime.equals(prepared["df"].datetime)
    assert np.isfinite(weather[["temp", "school", "holiday"]].to_numpy()).all()
    raw = prepared["df"].dt_raw.to_numpy(float)
    frozen = raw.copy()
    event = raw.copy()
    mask = weather.datetime.between("2020-01-01", END)
    rows = list(weather.loc[mask].itertuples(index=True))
    all_p, all_d, base_p, base_d, phases, old_rebuilt, event_parts, base_parts = [], [], [], [], [], [], [], []
    for row in rows:
        p0, d0, _ = probability_tables(row, dt, config, event=False)
        p1, d1, phase = probability_tables(row, dt, config, event=True)
        base_parts.append(expected_load(p0, d0, row, dt, config, last_pre_event))
        event_parts.append(expected_load(p1, d1, row, dt, config, last_pre_event))
        old_rebuilt.append(expected_load(p0, d0, row, dt, config, annual.params_at_year(2020)).sum())
        all_p.append(p1)
        all_d.append(d1)
        base_p.append(p0)
        base_d.append(d0)
        phases.append(phase)
    all_p, all_d, base_p, base_d = map(np.asarray, (all_p, all_d, base_p, base_d))
    event_parts, base_parts = np.asarray(event_parts), np.asarray(base_parts)
    assert all_p.shape == (4273, 6, 6) and all_d.shape == (4273, 6, 6, 9)
    for table in (all_p, all_d, base_p, base_d):
        assert np.isfinite(table).all() and np.all((0 <= table) & (table <= 1))
    np.testing.assert_allclose(all_p.sum(axis=2), 1., atol=1e-12)
    np.testing.assert_allclose(base_p.sum(axis=2), 1., atol=1e-12)
    assert np.all(event_parts[:, 4:] <= base_parts[:, 4:] + 1e-9)
    # Guard against silently changing the original engine or weather alignment.
    np.testing.assert_allclose(old_rebuilt, raw[mask], rtol=1e-8, atol=1e-6)
    frozen[mask] = base_parts.sum(axis=(1, 2))
    event[mask] = event_parts.sum(axis=(1, 2))
    before_school = weather.datetime < STOP_SCHOOL
    np.testing.assert_array_equal(frozen[before_school], event[before_school])
    assert np.any(np.abs(frozen - event) > 1e-6)
    fit_rows = prepared["split"]["scaler_fit_rows"]
    np.testing.assert_array_equal(raw[:fit_rows], frozen[:fit_rows])
    np.testing.assert_array_equal(frozen[:fit_rows], event[:fit_rows])
    probability_payload = dict(
        datetime=weather.loc[mask, "datetime"].astype(str).to_numpy(dtype=str),
        groups=np.asarray(COHORTS), states=np.asarray(STATES), devices=np.asarray(DEVICES),
        phase=np.asarray(phases), prior_activity=base_p, event_activity=all_p,
        prior_conditional_device=base_d, event_conditional_device=all_d,
        prior_group_device_mw=base_parts, event_group_device_mw=event_parts,
    )
    curves = {"OriginalTwin": raw, "FrozenTwin": frozen, "EventTwin": event}
    print("校验通过：原2020曲线复算一致，活动概率归一化，设备概率有效，停课前两组一致。")
    return prepared, curves, probability_payload


def scaled_with_twin(prepared, curve):
    info = prepared["models"]["EvolvingTwin"]
    values = info["scaled"].copy()
    rolling = pd.Series(curve).rolling(24, min_periods=1).mean().to_numpy()
    scaler = info["sc_f"]
    values[:, -1] = rolling * scaler.scale_[-1] + scaler.min_[-1]
    return values


def open_checkpoint(prepared, key):
    info = prepared["models"][key]
    check = torch.load(REFERENCE / "models" / f"{key}.pth", map_location="cpu", weights_only=True)
    assert check["input_size"] == info["scaled"].shape[1]
    for prefix, scaler in (("scL", prepared["sc_l"]), ("scF", info["sc_f"])):
        np.testing.assert_allclose(check[f"{prefix}_min"], scaler.min_)
        np.testing.assert_allclose(check[f"{prefix}_scale"], scaler.scale_)
    model = ex.QLSTM(check["input_size"], check["hidden"], check["layers"])
    model.load_state_dict(check["state_dict"])
    return model.eval()


def predict_lstm(model, arrays, prepared):
    dataset = ex.WindowDataset(arrays, prepared["load_n"], np.flatnonzero(prepared["test_mask"]))
    with torch.inference_mode():
        values = np.concatenate([model(x).numpy() for x, _ in DataLoader(dataset, batch_size=512)])
    return prepared["sc_l"].inverse_transform(values.reshape(-1, 1)).reshape(-1, 3)[:, 1]


def flat_window(arrays, mask):
    return np.stack([arrays[i:i + 24].reshape(-1) for i in np.flatnonzero(mask)])


def xgb_model(arrays, prepared):
    from xgboost import XGBRegressor

    cfg = prepared["cfg"]
    model = XGBRegressor(n_estimators=cfg["xgb_estimators"], max_depth=cfg["xgb_depth"],
                         learning_rate=cfg["xgb_lr"], tree_method="hist",
                         random_state=cfg["seed"], n_jobs=min(8, os.cpu_count() or 1))
    train = prepared["train_mask"]
    model.fit(flat_window(arrays, train), prepared["y"][train])
    return model


def report(hourly, predictions, out):
    records, clock_records, day_records = [], [], []
    for name, (start, end) in WINDOWS.items():
        subset = hourly.loc[(hourly.datetime >= start) & (hourly.datetime < end)].reset_index(drop=True)
        peak_load = subset.groupby(subset.datetime.dt.date).y.transform("max")
        near = subset.y >= .95 * peak_load
        days, peaks, exclusions = ex.daily_peak_metrics(subset, {k: k for k in predictions})
        assert not exclusions and len(subset) % 24 == 0
        day_records.append(days.assign(period=name))
        for key in predictions:
            point = ex.point_metrics(subset.y.to_numpy(), subset[key].to_numpy())
            near_error = (subset.loc[near, key] - subset.loc[near, "y"]).abs()
            peak = peaks.set_index("model").loc[key].to_dict()
            records.append(dict(period=name, model=key, **point, **peak,
                                near_peak_hours=int(near.sum()), near_peak_mae_mw=float(near_error.mean())))
            for label, lo, hi in [("morning", 6, 9), ("day", 6, 15), ("evening", 18, 23)]:
                group = subset.loc[subset.datetime.dt.hour.between(lo, hi)]
                e = group[key] - group.y
                clock_records.append(dict(period=name, model=key, clock=label, n=len(e),
                                          signed_bias_mw=e.mean(), mae_mw=e.abs().mean(),
                                          underprediction_rate=float((e < 0).mean())))
    results = pd.DataFrame(records)
    results.to_csv(out / "metrics_by_period.csv", index=False, encoding="utf-8-sig")
    effects = []
    primary = results.loc[results.period.eq("lockdown_primary")].set_index("model")
    for model in ("LSTM", "XGB"):
        base, intervention = primary.loc[[f"{model}_FrozenTwin", f"{model}_EventTwin"]].to_dict("records")
        for metric in ("near_peak_mae_mw", "mape_pct", "mae_mw", "rmse_mw",
                       "peak_mae_mw", "peak_time_mae_hours"):
            old, new = base[metric], intervention[metric]
            effects.append(dict(model_family=model, metric=metric, frozen=old, event=new,
                                reduction_pct=100 * (old - new) / old if old > 0 else None))
    pd.DataFrame(effects).to_csv(out / "lockdown_event_effect.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(clock_records).to_csv(out / "clock_errors.csv", index=False, encoding="utf-8-sig")
    pd.concat(day_records).to_csv(out / "daily_peaks.csv", index=False, encoding="utf-8-sig")
    rows = []
    for name, (start, end) in WINDOWS.items():
        subset = hourly.loc[(hourly.datetime >= start) & (hourly.datetime < end)]
        for key in ("OriginalTwin", "FrozenTwin", "EventTwin"):
            values = subset[f"raw_{key}"]
            rows.append(dict(period=name, twin_curve=key, n=len(subset),
                             pearson_r=subset.y.corr(values), reference_load_mean_mw=subset.y.mean(),
                             raw_twin_mean_mw=values.mean()))
    pd.DataFrame(rows).to_csv(out / "twin_curve_correlations.csv", index=False, encoding="utf-8-sig")
    return results


def export_probability_examples(payload, out):
    times = pd.DatetimeIndex(payload["datetime"])
    sample = times.isin(pd.to_datetime(
        ["2020-03-06 12:00", "2020-03-19 12:00", "2020-03-27 12:00",
         "2020-03-27 20:00", "2020-05-15 12:00", "2020-06-05 12:00"]))
    records = []
    for i in np.flatnonzero(sample):
        for j, group in enumerate(COHORTS):
            for k, state in enumerate(STATES):
                for ell, device in enumerate(DEVICES):
                    records.append(dict(datetime=str(times[i]), phase=payload["phase"][i], group=group,
                                        state=state, device=device, p_activity_frozen=payload["prior_activity"][i,j,k],
                                        p_activity_event=payload["event_activity"][i,j,k],
                                        p_device_given_state_frozen=payload["prior_conditional_device"][i,j,k,ell],
                                        p_device_given_state_event=payload["event_conditional_device"][i,j,k,ell]))
    pd.DataFrame(records).to_csv(out / "probability_examples_6x6x9.csv", index=False, encoding="utf-8-sig")


def dry_check():
    prepared, curves, payload = prepare()
    assert curves["EventTwin"].shape == prepared["df"].load.shape
    np.testing.assert_array_equal(payload["phase"][pd.DatetimeIndex(payload["datetime"]) < CURFEW], "normal")
    for key in ("NoTwin", "EvolvingTwin"):
        open_checkpoint(prepared, key)
    frozen = scaled_with_twin(prepared, curves["FrozenTwin"])
    event = scaled_with_twin(prepared, curves["EventTwin"])
    n = prepared["split"]["scaler_fit_rows"]
    np.testing.assert_allclose(frozen[:n], prepared["models"]["EvolvingTwin"]["scaled"][:n], atol=2e-7, rtol=1e-6)
    np.testing.assert_array_equal(frozen[:n], event[:n])
    np.testing.assert_array_equal(frozen[:, :-1], event[:, :-1])
    print("校验通过：权重、缩放器、训练段输入一致。尚未运行对比。")
    return prepared, curves, payload


def run_experiment(inputs=None):
    prepared, curves, payload = dry_check() if inputs is None else inputs
    now = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = OUTPUT / f"panama_event_{now}_{uuid4().hex[:6]}"
    out.mkdir(parents=True, exist_ok=False)
    print("输出目录", out, flush=True)
    for path in (Path(__file__), Path(ex.__file__), ENGINE, EVOLVER):
        shutil.copy2(path, out / path.name)
    metadata = dict(
        source_urls=SOURCES, config=prepared["cfg"], split=prepared["split"],
        phases={str(start): phase_at(start) for start in (STOP_SCHOOL, CURFEW, CLOSURES, LOCKDOWN, REOPEN_1, REOPEN_2)},
        school_override_start=str(STOP_SCHOOL), scenario_coefficients=PHASE,
        home_weights_day=HOME_WEIGHTS_DAY, home_weights_evening=HOME_WEIGHTS_EVENING,
        home_device_uplift={DEVICES[k]: v for k,v in HOME_DEVICE_UPLIFT.items()}, windows=WINDOWS,
        closed_or_idle_device_probability="0.25 times the active-state probability for transferred mass",
        time_zone="UTC-05:00", primary_metric="near_peak_mae_mw",
        interpretation="historical replay on previously inspected data; estimates are scenario assumptions",
        frozen_annual_parameters="2019 values held through 2020; original history through 2019",
        limits="The 2019 annual vintage, source school calendar and reanalysis weather were not independently audited for live-time availability. OriginalTwin uses retrospective 2020 macro values. Observed load lags are shared; evaluation is rolling one hour ahead.",
        unlabeled_control="No post-event load used to derive schedule coefficients. CND/ASEP aggregates are background only.",
        input_hashes={n: ex.sha256(DATA / n) for n in ("feature_matrix.csv","master_dataset.csv","dt_evo.csv","macro_panama.csv")},
        checkpoint_hashes={k: ex.sha256(REFERENCE / "models" / f"{k}.pth") for k in ("NoTwin","EvolvingTwin")},
    )
    ex.write_json(out / "protocol.json", metadata)
    np.savez_compressed(out / "probabilities_hourly_6x6x9.npz", **payload)
    export_probability_examples(payload, out)
    test = prepared["test_mask"]
    hourly = pd.DataFrame({"datetime": prepared["targets"][test], "y": prepared["y"][test]})
    hourly["phase"] = [phase_at(t) for t in hourly.datetime]
    raw_arrays = prepared["models"]["NoTwin"]["scaled"]
    original_cached = prepared["models"]["EvolvingTwin"]["scaled"]
    arrays = {key: scaled_with_twin(prepared, curve) for key, curve in curves.items()}
    np.testing.assert_allclose(arrays["OriginalTwin"], original_cached, atol=2e-7, rtol=1e-6)
    arrays["OriginalTwin"] = original_cached
    twin = open_checkpoint(prepared, "EvolvingTwin")
    print("逐时回放既有两套分位数LSTM权重……", flush=True)
    preds = {"LSTM_NoTwin": predict_lstm(open_checkpoint(prepared, "NoTwin"), raw_arrays, prepared)}
    for key, arr in arrays.items():
        preds[f"LSTM_{key}"] = predict_lstm(twin, arr, prepared)
    archived = pd.read_csv(REFERENCE / "hourly_predictions.csv", parse_dates=["datetime"])
    assert archived.datetime.equals(hourly.datetime)
    np.testing.assert_allclose(archived.y, hourly.y, rtol=0, atol=1e-6)
    for key, col in (("LSTM_NoTwin", "NoTwin_q50"), ("LSTM_OriginalTwin", "EvolvingTwin_q50")):
        np.testing.assert_allclose(archived[col], preds[key], rtol=1e-6, atol=1e-3)
    print("训练 XGBoost 基线及含孪生版本，使用同一训练日期和24小时输入窗……", flush=True)
    baseline = xgb_model(raw_arrays, prepared)
    xgb_twin = xgb_model(arrays["FrozenTwin"], prepared)
    baseline.save_model(str(out / "xgboost_no_twin.json"))
    xgb_twin.save_model(str(out / "xgboost_shared_twin.json"))
    preds["XGB_NoTwin"] = baseline.predict(flat_window(raw_arrays, test))
    for key in ("FrozenTwin", "EventTwin"):
        preds[f"XGB_{key}"] = xgb_twin.predict(flat_window(arrays[key], test))
    for key, values in preds.items():
        hourly[key] = ex.strict_1d(values, key)
    for key, values in curves.items():
        hourly[f"raw_{key}"] = values[24:][test]
    hourly.to_csv(out / "hourly_predictions.csv", index=False, encoding="utf-8-sig")
    results = report(hourly, preds, out)
    primary = results.loc[results.period.eq("lockdown_primary")]
    print(primary[["model","mape_pct","mae_mw","rmse_mw","near_peak_mae_mw",
                   "peak_mae_mw","peak_time_mae_hours"]].round(3).to_string(index=False))
    print("完成", out, flush=True)
    return out
