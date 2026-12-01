"""2020H1 scenario experiment. Importing this module never starts training."""
from __future__ import annotations
import os
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import json, time, hashlib, random, platform, uuid
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[3]
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler

BASE_FEATURES = ['hour_sin','hour_cos','dow_sin','dow_cos','month_sin','month_cos',
                 'is_weekend','is_holiday','lag_1','lag_2','lag_24','lag_48','lag_168',
                 'roll_mean_24','roll_max_24']
LABELS = {'SeasonalNaive24':'前24小时同周期预测', 'NoTwin':'无孪生分位数LSTM',
          'EvolvingTwin':'演化孪生分位数LSTM','XGBoost':'XGBoost（可选）'}

def default_config():
    return dict(data_dir=str(PROJECT_ROOT / 'data'),
                output_root=str(PROJECT_ROOT / 'data' / 'frozen' / 'audit_scenario'),
                seed=42, hidden=96, layers=2, batch=64, epochs=30, lr=0.001,
                seq_len=24, device='cpu', infer_batch=512, num_workers=0,
                train_end='2019-07-02 12:00:00', holdout_end='2019-12-31 23:00:00',
                test_start='2020-01-01 00:00:00', test_end='2020-06-27 00:00:00',
                case_start='2020-03-16 00:00:00', case_hours=48,
                run_xgboost=False, xgb_estimators=300, xgb_depth=4, xgb_lr=0.05)

def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')

def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def hourly_index(values, name):
    ts=pd.DatetimeIndex(pd.to_datetime(values))
    if ts.hasnans or ts.has_duplicates or not ts.is_monotonic_increasing:
        raise ValueError(name+': 时间戳缺失、重复或未排序')
    if len(ts)>1 and not np.all(np.diff(ts.to_numpy(dtype='datetime64[ns]')) == np.timedelta64(1,'h')):
        raise ValueError(name+': 非逐小时连续')
    return ts

def strict_1d(values, name):
    arr=np.asarray(values,dtype=np.float64)
    if arr.ndim!=1 or not len(arr) or not np.isfinite(arr).all():
        raise ValueError(name+': 必须为非空、有限的一维数组；禁止(n,1)广播')
    return arr

def point_metrics(y,pred):
    y=strict_1d(y,'y');p=strict_1d(pred,'pred')
    if y.shape!=p.shape:raise ValueError('预测与真实值形状不一致')
    if np.any(y<=0):raise ValueError('MAPE要求本实验负荷为正，禁止静默删除样本')
    e=p-y;ae=np.abs(e);ape=ae/y*100;ss=float(np.sum((y-y.mean())**2))
    return dict(n=len(y),mape_pct=float(ape.mean()),mae_mw=float(ae.mean()),
                rmse_mw=float(np.sqrt(np.mean(e**2))),bias_mw=float(e.mean()),
                r2=None if ss==0 else float(1-np.sum(e**2)/ss),
                abs_error_p90_mw=float(np.quantile(ae,.90)),
                abs_error_p95_mw=float(np.quantile(ae,.95)),
                ape_le_2_pct=float(np.mean(ape<=2)*100),ape_le_5_pct=float(np.mean(ape<=5)*100))

def seasonal_naive_24(df,targets):
    index=pd.DatetimeIndex(targets);lookup=df.set_index('datetime')['load']
    past=index-pd.Timedelta(hours=24)
    result=lookup.reindex(past).to_numpy(dtype=float)
    if not np.isfinite(result).all():raise ValueError('同周期基准缺少t−24小时真实负荷')
    assert (past<index).all()
    return result

def prepare_data(cfg):
    """Read-only preparation. No directory creation, training or file writes."""
    cfg=dict(cfg);root=Path(cfg['data_dir']);seq=int(cfg['seq_len'])
    if seq!=24:raise ValueError('本协议固定24小时输入，不应临时更改')
    paths={n:root/n for n in ['feature_matrix.csv','feature_meta.json','dt_evo.csv']}
    df=pd.read_csv(paths['feature_matrix.csv'],parse_dates=['datetime'])
    dt=pd.read_csv(paths['dt_evo.csv'],parse_dates=['datetime'])
    hourly_index(df.datetime,'feature_matrix');hourly_index(dt.datetime,'dt_evo')
    if dt.datetime.duplicated().any():raise ValueError('孪生时间戳重复')
    n_raw=len(df)
    df=df.merge(dt[['datetime','dt_raw']],on='datetime',how='left',validate='one_to_one')
    if len(df)!=n_raw:raise ValueError('合并改变样本数')
    # Match the existing independent notebook: rolling mean on the merged feature axis.
    df['dt24']=df.dt_raw.rolling(24,min_periods=1).mean()
    cols=['load']+BASE_FEATURES+['dt24']
    if not np.isfinite(df[cols].to_numpy(dtype=float)).all():raise ValueError('输入存在缺失/非有限值')
    # Causal check: these columns refer only to the input row and its past.
    for k in [1,2,24,48,168]:
        np.testing.assert_allclose(df[f'lag_{k}'].iloc[k:],df.load.shift(k).iloc[k:],atol=1e-6,rtol=0)
    for col,expected in [('roll_mean_24',df.load.rolling(24).mean()),('roll_max_24',df.load.rolling(24).max())]:
        np.testing.assert_allclose(df[col].iloc[23:],expected.iloc[23:],atol=1e-6,rtol=0)
    ts=hourly_index(df.datetime.iloc[seq:],'targets')
    train=ts<=pd.Timestamp(cfg['train_end'])
    holdout=(ts>pd.Timestamp(cfg['train_end']))&(ts<=pd.Timestamp(cfg['holdout_end']))
    test=(ts>=pd.Timestamp(cfg['test_start']))&(ts<=pd.Timestamp(cfg['test_end']))
    if not np.all(train.astype(int)+holdout.astype(int)+test.astype(int)==1):raise ValueError('划分重叠或存在未归组目标')
    assert (int(train.sum()),int(holdout.sum()),int(test.sum()))==(39204,4379,4273)
    assert ts[train][-1]+pd.Timedelta(hours=1)==ts[holdout][0]
    assert ts[holdout][-1]+pd.Timedelta(hours=1)==ts[test][0]
    fit=df.datetime<=pd.Timestamp(cfg['train_end'])
    assert df.loc[fit,'datetime'].max()<ts[holdout][0]
    sc_l=MinMaxScaler().fit(df.loc[fit,['load']].to_numpy())
    load_n=sc_l.transform(df[['load']].to_numpy()).astype(np.float32)
    prepared={}
    for key,feat_cols in [('NoTwin',BASE_FEATURES),('EvolvingTwin',BASE_FEATURES+['dt24'])]:
        sc_f=MinMaxScaler().fit(df.loc[fit,feat_cols].to_numpy())
        f_n=sc_f.transform(df[feat_cols].to_numpy()).astype(np.float32)
        scaled=np.ascontiguousarray(np.concatenate([load_n,f_n],axis=1),dtype=np.float32)
        assert scaled.shape==(len(df),16 if key=='NoTwin' else 17)
        prepared[key]=dict(scaled=scaled,sc_f=sc_f,feat_cols=list(feat_cols))
    np.testing.assert_array_equal(prepared['NoTwin']['scaled'],prepared['EvolvingTwin']['scaled'][:,:16])
    y=df.load.iloc[seq:].to_numpy(dtype=np.float64)
    base=seasonal_naive_24(df,ts[test])
    split={name:dict(start=str(ts[mask][0]),end=str(ts[mask][-1]),n=int(mask.sum()))
           for name,mask in [('train',train),('reserved_holdout',holdout),('test',test)]}
    split.update(rows_raw=n_raw,targets=len(ts),scaler_fit_rows=int(fit.sum()),
                 scaler_fit_end=str(df.loc[fit,'datetime'].max()),hourly_continuous=True,
                 no_twin_input_dim=16,twin_input_dim=17,dt24='24-hour rolling mean; not lag24',
                 forecast='hourly rolling one-step, X[t-24:t] -> y[t]',
                 holdout_role='reserved; not trained, not used to choose methods/epochs',
                 case_fixed_before_test=dict(start=cfg['case_start'],hours=cfg['case_hours']),
                 baseline='SeasonalNaive24[t] = observed_load[t-24h]')
    print(pd.DataFrame(split[k] for k in ['train','reserved_holdout','test']).set_axis(['train','reserved','test']).to_string())
    print('输入维度16/17；公共16维逐元素一致；训练外缩放器未fit；t−24基准已对齐。')
    return dict(cfg=cfg,df=df,targets=ts,y=y,load_n=load_n,models=prepared,train_mask=train,
                holdout_mask=holdout,test_mask=test,sc_l=sc_l,baseline=base,split=split,source_paths=paths)

class WindowDataset(Dataset):
    def __init__(self,scaled,load_n,target_sample_indices,seq_len=24):
        self.data=torch.from_numpy(scaled);self.load=torch.from_numpy(load_n)
        self.indices=np.asarray(target_sample_indices,dtype=np.int64);self.seq_len=seq_len
    def __len__(self):return len(self.indices)
    def __getitem__(self,k):
        start=int(self.indices[k]);end=start+self.seq_len
        return self.data[start:end],self.load[end]

class QLSTM(nn.Module):
    def __init__(self,input_size,hidden=96,layers=2):
        super().__init__();self.lstm=nn.LSTM(input_size,hidden,layers,batch_first=True);self.fc=nn.Linear(hidden,3)
    def forward(self,x):
        out,_=self.lstm(x);return self.fc(out[:,-1,:])

def pinball_loss(pred,target):
    if pred.ndim!=2 or pred.shape[1]!=3 or target.shape!=(pred.shape[0],1):
        raise ValueError('pinball: pred必须(B,3)，target必须(B,1)')
    diff=target-pred
    q=pred.new_tensor([.1,.5,.9]).view(1,3)
    return torch.maximum(q*diff,(q-1)*diff).mean()

def reset_seed(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True)

def train_and_predict(key,p,out):
    cfg=p['cfg'];reset_seed(cfg['seed']);device=torch.device(cfg['device'])
    if device.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA不可用，请使用cpu')
    info=p['models'][key];model=QLSTM(info['scaled'].shape[1],cfg['hidden'],cfg['layers']).to(device)
    train_idx=np.flatnonzero(p['train_mask']);test_idx=np.flatnonzero(p['test_mask'])
    train_ds=WindowDataset(info['scaled'],p['load_n'],train_idx,cfg['seq_len'])
    # Dedicated shuffle generator: both models see the same batch order.
    generator=torch.Generator().manual_seed(cfg['seed'])
    loader=DataLoader(train_ds,batch_size=cfg['batch'],shuffle=True,generator=generator,
                      num_workers=cfg['num_workers'],drop_last=False)
    opt=torch.optim.Adam(model.parameters(),lr=cfg['lr']);losses=[];begin=time.perf_counter()
    for epoch in range(1,cfg['epochs']+1):
        model.train();total=0.;n=0
        for bx,by in loader:
            bx=bx.to(device);by=by.to(device);opt.zero_grad(set_to_none=True)
            loss=pinball_loss(model(bx),by)
            if not torch.isfinite(loss):raise RuntimeError('非有限训练损失')
            loss.backward();opt.step();total+=loss.item()*len(bx);n+=len(bx)
        losses.append(dict(model=key,epoch=epoch,pinball_train=total/n))
        print(f'[{key}] epoch {epoch:02}/{cfg["epochs"]} loss={total/n:.6f}',flush=True)
    # Fixed final epoch; no test-set selection, early stopping or residual correction.
    checkpoint=dict(state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},
                    input_size=info['scaled'].shape[1],hidden=cfg['hidden'],layers=cfg['layers'],
                    feat_cols=info['feat_cols'],scL_min=p['sc_l'].min_.tolist(),scL_scale=p['sc_l'].scale_.tolist(),
                    scF_min=info['sc_f'].min_.tolist(),scF_scale=info['sc_f'].scale_.tolist(),
                    config=cfg,split=p['split'])
    torch.save(checkpoint,out/'models'/f'{key}.pth')
    test_ds=WindowDataset(info['scaled'],p['load_n'],test_idx,cfg['seq_len'])
    test_loader=DataLoader(test_ds,batch_size=cfg['infer_batch'],shuffle=False,num_workers=0)
    model.eval();chunks=[]
    with torch.inference_mode():
        for bx,_ in test_loader:chunks.append(model(bx.to(device)).cpu().numpy())
    qn=np.concatenate(chunks,axis=0)
    q=p['sc_l'].inverse_transform(qn.reshape(-1,1)).reshape(-1,3).astype(np.float64)
    assert q.shape==(len(test_idx),3) and np.isfinite(q).all()
    print(f'[{key}] 完成，耗时 {(time.perf_counter()-begin)/60:.1f} 分钟；测试预测已保存。',flush=True)
    return q,losses

def daily_peak_metrics(hourly,pred_cols):
    rows=[];excluded=[]
    for day,g in hourly.groupby(hourly.datetime.dt.date,sort=True):
        ts=hourly_index(g.datetime,str(day))
        if len(g)!=24 or list(ts.hour)!=list(range(24)):
            excluded.append(dict(date=str(day),hours=len(g),reason='not a complete calendar day'));continue
        true=g.loc[g.y.idxmax()]
        for key,col in pred_cols.items():
            forecast=g.loc[g[col].idxmax()]
            signed=float(forecast[col]-true.y);shift=float((forecast.datetime-true.datetime).total_seconds()/3600)
            rows.append(dict(date=str(day),model=key,true_peak_time=str(true.datetime),pred_peak_time=str(forecast.datetime),
                             true_peak_mw=float(true.y),pred_peak_mw=float(forecast[col]),peak_error_mw=signed,
                             peak_abs_error_mw=abs(signed),peak_ape_pct=abs(signed)/float(true.y)*100,
                             peak_shift_hours=shift,peak_abs_time_error_hours=abs(shift),within_1h=int(abs(shift)<=1)))
    daily=pd.DataFrame(rows);summary=[]
    if daily.empty:raise ValueError('没有完整日，无法计算日峰值指标')
    for key,g in daily.groupby('model',sort=False):
        summary.append(dict(model=key,complete_days=len(g),peak_mae_mw=float(g.peak_abs_error_mw.mean()),
                            peak_mape_pct=float(g.peak_ape_pct.mean()),
                            peak_time_mae_hours=float(g.peak_abs_time_error_hours.mean()),
                            peak_time_median_hours=float(g.peak_abs_time_error_hours.median()),
                            peak_within_1h_pct=float(g.within_1h.mean()*100)))
    return daily,pd.DataFrame(summary),excluded

def optional_xgboost(p,out):
    from xgboost import XGBRegressor
    cfg=p['cfg'];raw=p['models']['NoTwin']['scaled'];seq=cfg['seq_len']
    def flatten(mask):
        return np.stack([raw[i:i+seq].reshape(-1) for i in np.flatnonzero(mask)])
    # Same available 24x16 input information as NoTwin; no current target load.
    xtr=flatten(p['train_mask']);xte=flatten(p['test_mask'])
    model=XGBRegressor(n_estimators=cfg['xgb_estimators'],max_depth=cfg['xgb_depth'],
                       learning_rate=cfg['xgb_lr'],subsample=1.,colsample_bytree=1.,
                       tree_method='hist',random_state=cfg['seed'],n_jobs=max(1,min(8,os.cpu_count() or 1)))
    model.fit(xtr,p['y'][p['train_mask']]);model.save_model(out/'models'/'XGBoost.json')
    return strict_1d(model.predict(xte),'XGBoost')

def export_results(p,q_by_model,out,losses):
    ts=p['targets'][p['test_mask']];y=p['y'][p['test_mask']]
    hourly=pd.DataFrame(dict(datetime=ts,y=y,SeasonalNaive24=p['baseline']))
    pred_cols={'SeasonalNaive24':'SeasonalNaive24'}
    for key,q in q_by_model.items():
        if key=='XGBoost':hourly[key]=q;pred_cols[key]=key
        else:
            for j,name in enumerate(['q10','q50','q90']):hourly[f'{key}_{name}']=q[:,j]
            pred_cols[key]=f'{key}_q50'
    assert len(hourly)==4273;hourly_index(hourly.datetime,'exported test')
    point=[]
    for key,col in pred_cols.items():
        metrics=point_metrics(y,hourly[col].to_numpy());point.append(dict(model=key,**metrics))
        hourly[f'{key}_error_mw']=hourly[col]-hourly.y
        hourly[f'{key}_abs_error_mw']=hourly[f'{key}_error_mw'].abs()
    point=pd.DataFrame(point)
    daily,peak,excluded=daily_peak_metrics(hourly,pred_cols)
    assert set(peak.complete_days)=={178},'完整日数与预定178日不一致'
    monthly=[]
    for month,g in hourly.groupby(hourly.datetime.dt.to_period('M'),sort=True):
        for key,col in pred_cols.items():monthly.append(dict(month=str(month),model=key,**point_metrics(g.y.to_numpy(),g[col].to_numpy())))
    start=pd.Timestamp(p['cfg']['case_start']);end=start+pd.Timedelta(hours=p['cfg']['case_hours'])
    case=hourly[(hourly.datetime>=start)&(hourly.datetime<end)].copy()
    assert len(case)==p['cfg']['case_hours'],'预定案例片段不完整，禁止自动改选有利时段'
    case_metrics=pd.DataFrame([dict(model=k,**point_metrics(case.y.to_numpy(),case[c].to_numpy())) for k,c in pred_cols.items()])
    gains=[]
    all_metrics=point.set_index('model').join(peak.set_index('model').drop(columns='complete_days'))
    compare_keys=['mape_pct','mae_mw','rmse_mw','peak_mae_mw','peak_mape_pct','peak_time_mae_hours']
    for baseline in [k for k in pred_cols if k!='EvolvingTwin']:
        for metric in compare_keys:
            b=float(all_metrics.loc[baseline,metric]);v=float(all_metrics.loc['EvolvingTwin',metric])
            gains.append(dict(baseline=baseline,model='EvolvingTwin',metric=metric,baseline_value=b,model_value=v,
                              improvement_pct=None if b==0 else (b-v)/b*100))
    for name,table in [('hourly_predictions',hourly),('point_metrics',point),('daily_peaks',daily),
                       ('peak_summary',peak),('monthly_metrics',pd.DataFrame(monthly)),
                       ('relative_gains',pd.DataFrame(gains)),('case_hourly',case),('case_metrics',case_metrics),
                       ('training_losses',pd.DataFrame(losses))]:
        table.to_csv(out/(name+'.csv'),index=False,encoding='utf-8-sig')
    crossings={}
    for key,q in q_by_model.items():
        if key!='XGBoost':crossings[key]=dict(n=len(q),order_violations=int(np.sum((q[:,0]>q[:,1])|(q[:,1]>q[:,2]))))
    write_json(out/'evaluation_audit.json',dict(excluded_peak_days=excluded,quantile_order=crossings,
              point_metrics_use='q50 only; no CQR or coverage calculation',peak_tie_rule='earliest maximum within each complete calendar day',
              partial_last_day='2020-06-27 00:00 retained for hourly metrics, excluded from daily peaks',
              case_selection='fixed in config before training; no best-case selection',
              single_seed=True,new_experiment_not_original_v5_score=True))
    return dict(hourly=hourly,point=point,daily=daily,peak=peak,case=case,pred_cols=pred_cols,gains=pd.DataFrame(gains))

def make_figures(result,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],
                         'axes.unicode_minus':False,'font.size':11,'figure.dpi':150})
    colors={'SeasonalNaive24':'#8395AA','NoTwin':'#DE8C31','EvolvingTwin':'#078B9B','XGBoost':'#7F69B1'}
    case=result['case'];pred_cols=result['pred_cols'];hourly=result['hourly']
    fig,axs=plt.subplots(2,1,figsize=(13,6),sharex=True,gridspec_kw={'height_ratios':[2,1]})
    axs[0].plot(case.datetime,case.y,color='#222D38',lw=2,label='真实负荷')
    for key,col in pred_cols.items():
        axs[0].plot(case.datetime,case[col],color=colors[key],lw=1.3,label=LABELS[key])
        axs[1].plot(case.datetime,case[col]-case.y,color=colors[key],lw=1.2,label=LABELS[key])
    axs[0].set_ylabel('负荷 / MW');axs[0].legend(ncol=2,fontsize=9)
    axs[0].set_title('固定两天案例：三种方法同时间轴对照（非优选最佳片段）')
    axs[1].axhline(0,color='#333333',lw=.8);axs[1].set_ylabel('预测−真实 / MW');axs[1].set_xlabel('时间（UTC−05:00）')
    for ax in axs:ax.grid(axis='y',alpha=.2)
    fig.tight_layout();fig.savefig(out/'figures'/'01_case_predictions_and_errors.png');plt.close(fig)
    # Full-day heatmap directly shows where twin helps and where it hurts.
    imp=hourly[['datetime']].copy()
    imp['delta']=(hourly.NoTwin_q50-hourly.y).abs()-(hourly.EvolvingTwin_q50-hourly.y).abs()
    imp['day']=imp.datetime.dt.date;imp['hour']=imp.datetime.dt.hour
    heat=imp.pivot(index='day',columns='hour',values='delta').dropna()
    limit=max(1.,float(np.abs(heat.to_numpy()).max()))
    fig,ax=plt.subplots(figsize=(11,6));im=ax.imshow(heat.to_numpy(),aspect='auto',cmap='BrBG',vmin=-limit,vmax=limit)
    step=max(1,len(heat)//8);ix=list(range(0,len(heat),step));ax.set_yticks(ix,[str(heat.index[k]) for k in ix]);ax.set_xticks([0,6,12,18,23])
    ax.set_xlabel('小时');ax.set_title('孪生增益热力图：无孪生绝对误差−演化孪生绝对误差；正值改善，负值变差')
    fig.colorbar(im,ax=ax,label='绝对误差减少 / MW');fig.tight_layout();fig.savefig(out/'figures'/'02_twin_gain_heatmap.png');plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(12,4.5))
    keys=list(pred_cols)
    axs[0].boxplot([result['daily'].query('model == @k').peak_abs_error_mw.to_numpy() for k in keys],tick_labels=[LABELS[k] for k in keys],showmeans=True)
    axs[1].boxplot([result['daily'].query('model == @k').peak_abs_time_error_hours.to_numpy() for k in keys],tick_labels=[LABELS[k] for k in keys],showmeans=True)
    axs[0].set_ylabel('日峰值绝对误差 / MW');axs[1].set_ylabel('日峰值绝对时间误差 / 小时')
    for ax in axs:ax.tick_params(axis='x',rotation=18,labelsize=9);ax.grid(axis='y',alpha=.2)
    fig.suptitle('178个完整日：高峰判断的大小与时刻');fig.tight_layout();fig.savefig(out/'figures'/'03_daily_peak_boxplots.png');plt.close(fig)

def run_experiment(prepared):
    p=prepared;cfg=p['cfg'];root=Path(cfg['output_root'])
    out=root/(time.strftime('2020H1_scenario_%Y%m%d_%H%M%S_')+uuid.uuid4().hex[:6])
    out.mkdir(parents=True,exist_ok=False);(out/'models').mkdir();(out/'figures').mkdir()
    print('本次独立输出目录：',out,flush=True)
    write_json(out/'protocol.json',dict(config=cfg,split=p['split'],features={k:v['feat_cols'] for k,v in p['models'].items()},
               purpose='historical one-hour-ahead load tracking and daily peak evaluation; not real dispatch or COVID causal proof',
               twin_prior_scope='existing dt_evo.csv used as supplied; its generation protocol and causal attribution are not revalidated here',
               software=dict(python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,pandas=pd.__version__)))
    write_json(out/'source_hashes.json',{k:dict(path=str(v),sha256=sha256(v)) for k,v in p['source_paths'].items()})
    q_by_model={};losses=[]
    for key in ['NoTwin','EvolvingTwin']:
        q,log=train_and_predict(key,p,out);q_by_model[key]=q;losses.extend(log)
        pd.DataFrame(dict(datetime=p['targets'][p['test_mask']],y=p['y'][p['test_mask']],q10=q[:,0],q50=q[:,1],q90=q[:,2])).to_csv(out/f'{key}_hourly_test.csv',index=False,encoding='utf-8-sig')
    if cfg['run_xgboost']:q_by_model['XGBoost']=optional_xgboost(p,out)
    result=export_results(p,q_by_model,out,losses)
    # Figure errors never discard completed model/data results.
    try:make_figures(result,out)
    except Exception as exc:
        (out/'figure_error.txt').write_text(repr(exc),encoding='utf-8');print('图像生成失败，CSV/模型已保存：',repr(exc))
    print('\n整体指标：\n',result['point'].round(4).to_string(index=False))
    print('\n日峰值指标：\n',result['peak'].round(4).to_string(index=False))
    print('\n演化孪生相对改善（负数代表变差）：\n',result['gains'].round(4).to_string(index=False))
    print('\n完成。请回传整个目录：',out)
    return out,result

def run_self_checks():
    """Small deterministic checks: no optimizer, training or global-array replacement."""
    y=np.array([10.,20.,30.]);assert point_metrics(y,y)['rmse_mw']==0
    try:point_metrics(y[:,None],y)
    except ValueError:pass
    else:raise AssertionError('二维广播防护失败')
    try:point_metrics(y,y[:-1])
    except ValueError:pass
    else:raise AssertionError('长度防护失败')
    loss=pinball_loss(torch.tensor([[8.,10.,12.]]),torch.tensor([[10.]]))
    assert abs(float(loss)-2*.2/3)<1e-6
    ts=pd.date_range('2020-01-01',periods=72,freq='h');raw=pd.DataFrame({'datetime':ts,'load':np.arange(72,dtype=float)+100})
    np.testing.assert_array_equal(seasonal_naive_24(raw,ts[24:]),raw.load.to_numpy()[:-24])
    full=pd.DataFrame({'datetime':ts[:24],'y':np.arange(24,dtype=float)+100})
    full['pred']=full.y
    daily,summary,excluded=daily_peak_metrics(full,{'same':'pred'})
    assert summary.iloc[0].peak_mae_mw==0 and summary.iloc[0].peak_time_mae_hours==0 and not excluded
    # Shape check only. Save/restore RNG to avoid changing subsequent initialization.
    state=torch.random.get_rng_state()
    try:
        with torch.inference_mode():
            for size in [16,17]:assert QLSTM(size)(torch.zeros(2,24,size)).shape==(2,3)
    finally:torch.random.set_rng_state(state)
    print('机制检查通过：形状防广播、基准时间对齐、Pinball公式、日峰值公式、16/17维前向形状。未训练。')
