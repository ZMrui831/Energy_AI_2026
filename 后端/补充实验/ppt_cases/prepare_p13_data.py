from pathlib import Path
import numpy as np,pandas as pd,json,importlib.util
R = Path(__file__).resolve().parents[3]
W = R / "data" / "ppt_cases"
df=pd.read_csv(R/"data/dt_evo.csv",parse_dates=["datetime"]).set_index("datetime")
assert df.index.is_unique and (df.index.to_series().diff().dropna()==pd.Timedelta(hours=1)).all()
df["dt24"]=df.dt_raw.rolling(24,min_periods=1).mean()
seg=df.loc["2019-06-14":"2019-06-16"]
assert len(seg)==72
npz=np.load(R/"webui/cache/data.npz")
ts=pd.to_datetime(npz["datetime"].astype("datetime64[s]"))
mask=(ts>=pd.Timestamp("2019-06-15"))&(ts<pd.Timestamp("2019-06-16"))
spec=importlib.util.spec_from_file_location("v5_engine",R/"webui/app/dt_engine.py")
eng=importlib.util.module_from_spec(spec);spec.loader.exec_module(eng)
cfg=eng.DTConfig()
weather=pd.DataFrame({"temp":npz["temp"][mask],"hour":ts[mask].hour,
"is_weekend":npz["is_weekend"][mask],"is_holiday":npz["is_holiday"][mask],
"school":npz["school_period"][mask]},index=ts[mask])
base,parts=eng.DigitalTwinEngine(cfg).simulate(weather)
new_cfg=eng.DTConfig();new_cfg.ac_cool_temp_threshold+=1
modified,parts1=eng.DigitalTwinEngine(new_cfg).simulate(weather)
cool=sum(dc["空调_制冷"] for dc in parts.values())
cool1=sum(dc["空调_制冷"] for dc in parts1.values())
other=base-cool;other1=modified-cool1
np.testing.assert_allclose(other,other1,atol=1e-10)
np.testing.assert_allclose(sum(sum(dc.values()) for dc in parts.values()),base,atol=1e-10)
np.testing.assert_allclose(base,npz["dt_baseline_raw"][mask],atol=1e-10)
pen=lambda t,thr:np.where(t<thr,0,cfg.ac_max_penetration/(1+np.exp(-(t-thr)*cfg.ac_curve_steepness)))
savings=npz["w_cool"].sum(axis=0)*(pen(npz["temp"],26)-pen(npz["temp"],27))
print("saved legacy scenario means",savings.mean(),savings[np.isin(ts.month,[6,7,8])].mean())
np.testing.assert_allclose(base-modified,savings[mask],atol=1e-10)
peak=int(np.argmax(base-modified))
out=dict(segment=dict(datetime=[str(t) for t in seg.index],raw=seg.dt_raw.tolist(),dt24=seg.dt24.tolist()),
scenario=dict(datetime=[str(t) for t in ts[mask]],base=base.tolist(),modified=modified.tolist(),
cool=cool.tolist(),cool_modified=cool1.tolist(),other=other.tolist(),peak_hour=peak,
peak_change=float((base-modified)[peak]),daily_mean_change=float((base-modified).mean()),
threshold0=cfg.ac_cool_temp_threshold,threshold1=new_cfg.ac_cool_temp_threshold),
legacy_annual=float(savings.mean()),legacy_high=float(savings[np.isin(ts.month,[6,7,8])].mean()))
(W/"paired_data.json").write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf-8")
seg.to_csv(W/"dt24_72h.csv",encoding="utf-8-sig")
pd.DataFrame({"datetime":ts[mask],"baseline_total":base,"modified_total":modified,"cool":cool,"cool_modified":cool1,"other":other}).to_csv(W/"cooling_paired_day.csv",index=False,encoding="utf-8-sig")
print("day",base.min(),base.max(),"max difference",peak,out["scenario"]["peak_change"])

