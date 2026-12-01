# -*- coding: utf-8 -*-
import os, json, argparse
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import MinMaxScaler

torch.set_num_threads(max(1, os.cpu_count() or 1))

class QLSTM(nn.Module):
    def __init__(self, input_size, hidden=96, layers=2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden, layers, batch_first=True)
        self.fc = nn.Linear(hidden, 3)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])

def quantile_loss(pred, target, qs=(0.1, 0.5, 0.9)):
    target = target.repeat(1, pred.shape[1])
    d = target - pred
    q = torch.tensor(qs, device=pred.device).view(1, -1)
    return torch.max(q * d, (q - 1) * d).mean()

def build_xy(df, cols, lookback=24):
    load = df['load'].values.reshape(-1, 1)
    feat = df[cols].values
    L = MinMaxScaler().fit_transform(load)
    F = MinMaxScaler().fit_transform(feat)
    X, y = [], []
    for i in range(len(load) - lookback):
        X.append(np.concatenate([L[i:i+lookback], F[i:i+lookback]], axis=1))
        y.append(L[i+lookback])
    return np.array(X), np.array(y)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data/feature_matrix.csv')
    ap.add_argument('--meta', default='data/feature_meta.json')
    ap.add_argument('--tr-end', required=True)
    ap.add_argument('--te-start', required=True)
    ap.add_argument('--te-end', required=True)
    ap.add_argument('--hidden', type=int, default=96)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    df = pd.read_csv(args.data, parse_dates=['datetime'])
    meta = json.load(open(args.meta, encoding='utf-8'))
    g = meta['groups']
    cols = [c for c in (g['A'] + g['B']) if c != 'school_period']

    mask = ((df['datetime'] <= pd.Timestamp(args.tr_end)) |
            ((df['datetime'] >= pd.Timestamp(args.te_start)) &
             (df['datetime'] <= pd.Timestamp(args.te_end))))
    sub = df[mask].copy().reset_index(drop=True)
    split = int(sub.index[sub['datetime'] <= pd.Timestamp(args.tr_end)].max() + 1)

    X, y = build_xy(sub, cols)
    n_tr = split - 24
    tr_sl = slice(0, n_tr)
    te_sl = slice(n_tr, None)

    model = QLSTM(X.shape[-1], args.hidden)
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    loader = DataLoader(TensorDataset(torch.FloatTensor(X[tr_sl]),
                                      torch.FloatTensor(y[tr_sl])),
                        batch_size=args.batch, shuffle=True)
    for ep in range(args.epochs):
        model.train()
        for bx, by in loader:
            opt.zero_grad()
            loss = quantile_loss(model(bx), by)
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        qte = model(torch.FloatTensor(X[te_sl])).numpy()
    scL = MinMaxScaler().fit(sub['load'].values[:split].reshape(-1, 1))
    y_real = scL.inverse_transform(y[te_sl]).flatten()
    q50 = scL.inverse_transform(qte[:, 1].reshape(-1, 1)).flatten()

    mae = np.mean(np.abs(y_real - q50))
    rmse = np.sqrt(np.mean((y_real - q50) ** 2))
    mape = np.mean(np.abs((y_real - q50) / y_real)) * 100
    print(f'MAPE={mape:.3f} MAE={mae:.2f} RMSE={rmse:.2f}')

if __name__ == '__main__':
    main()
