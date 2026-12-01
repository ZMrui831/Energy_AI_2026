# -*- coding: utf-8 -*-
"""导出 UI 部署用权重：2020H1 演化DT 模型 + scaler"""
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
import json, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import MinMaxScaler

torch.set_num_threads(max(1, os.cpu_count() or 1))
DATA = r'C:\Users\54958\Desktop\Jackpot\data'
MODELS = r'C:\Users\54958\Desktop\Jackpot\models'
os.makedirs(MODELS, exist_ok=True)
SEED = 42; HIDDEN = 96; BATCH = 64; EPOCHS = 30; ALPHA = 0.90
torch.manual_seed(SEED); np.random.seed(SEED)

df = pd.read_csv(f'{DATA}\\feature_matrix.csv', parse_dates=['datetime'])
meta = json.load(open(f'{DATA}\\feature_meta.json', encoding='utf-8'))
G = meta['groups']
COLS = [c for c in (G['A_日历'] + G['B_负荷动力学']) if c != 'school_period']

class QLSTM(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.lstm = nn.LSTM(input_size, HIDDEN, 2, batch_first=True)
        self.fc = nn.Linear(HIDDEN, 3)
    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])

def qloss(pred, t, qs=(0.1, 0.5, 0.9)):
    t = t.repeat(1, pred.shape[1])
    d = t - pred
    q = torch.tensor(qs, device=pred.device).view(1, -1)
    return torch.max(q * d, (q - 1) * d).mean()

# 2020H1 演化DT 窗口（UI 演示模型）
tr_end = '2019-12-31'; te_start = '2020-01-01'; te_end = '2020-06-27'
use_dt = True

sub = df[(df['datetime'] <= pd.Timestamp(tr_end)) |
         ((df['datetime'] >= pd.Timestamp(te_start)) & (df['datetime'] <= pd.Timestamp(te_end)))].copy()
split = int(sub.index[sub['datetime'] <= pd.Timestamp(tr_end)].max() + 1 - sub.index[0])
load = sub['load'].values.reshape(-1, 1)
feat_cols = COLS + (['dt24'] if use_dt else [])

if use_dt:
    dt_df = pd.read_csv(f'{DATA}\\dt_evo.csv', parse_dates=['datetime']).rename(columns={'dt_raw': 'dt'})
    sub = sub.merge(dt_df, on='datetime', how='left')
    sub['dt'] = sub['dt'].ffill().bfill()
    sub['dt24'] = sub['dt'].rolling(24, min_periods=1).mean()

feat = sub[feat_cols].values
scL = MinMaxScaler().fit(load[:split]); scF = MinMaxScaler().fit(feat[:split])
L = scL.transform(load); F = scF.transform(feat)
X, y = [], []
for i in range(len(load) - 24):
    X.append(np.concatenate([L[i:i+24], F[i:i+24]], axis=1))
    y.append(L[i+24])
X = np.array(X); y = np.array(y)
n_tr = split - 24
tr_sl = slice(0, n_tr)

torch.manual_seed(SEED)
mdl = QLSTM(X.shape[-1])
opt = torch.optim.Adam(mdl.parameters(), lr=0.001)
loader = DataLoader(TensorDataset(torch.FloatTensor(X[tr_sl]), torch.FloatTensor(y[tr_sl])),
                    batch_size=BATCH, shuffle=True)
print(f'训练 2020H1 演化DT（input_size={X.shape[-1]}）...', flush=True)
t0 = time.time()
for ep in range(EPOCHS):
    mdl.train()
    for bx, by in loader:
        opt.zero_grad(); l = qloss(mdl(bx), by); l.backward(); opt.step()
print(f'训练完成 {time.time()-t0:.0f}s')

torch.save({
    'state_dict': mdl.state_dict(),
    'input_size': X.shape[-1],
    'hidden': HIDDEN,
    'feat_cols': feat_cols,
    'scL_min': scL.min_.tolist(), 'scL_scale': scL.scale_.tolist(),
    'scF_min': scF.min_.tolist(), 'scF_scale': scF.scale_.tolist(),
}, f'{MODELS}\\v3_deploy.pth')
print(f'已存 models\\v3_deploy.pth（{X.shape[-1]} 维）')
