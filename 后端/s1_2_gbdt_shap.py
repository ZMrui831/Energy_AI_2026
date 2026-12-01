# -*- coding: utf-8 -*-
"""S1-2: GBDT + SHAP 特征重要性初筛（AI 侧快基线，分钟级）
输入: data/feature_matrix.csv（30 维候选）
输出: data/feature_importance.csv（SHAP 排序 + xgboost gain 双口径）
      申报插图/图-特征重要性-SHAP.png
"""
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

import xgboost as xgb
import shap

DATA = r'C:\Users\54958\Desktop\Jackpot\data'
OUT = r'C:\Users\54958\Desktop\Jackpot\申报插图'

meta = json.load(open(f'{DATA}\\feature_meta.json', encoding='utf-8'))
group_of = {}
for g, cols in meta['groups'].items():
    for c in cols:
        group_of[c] = g

df = pd.read_csv(f'{DATA}\\feature_matrix.csv', parse_dates=['datetime'])
feat_cols = [c for c in df.columns if c not in ('datetime', 'load')]
X = df[feat_cols].values
y = df['load'].values

# 初筛划分：简单时间 80/20（与最终多窗口协议无关）
split = int(len(df) * 0.8)
X_tr, X_te = X[:split], X[split:]
y_tr, y_te = y[:split], y[split:]

model = xgb.XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=6,
                         subsample=0.9, colsample_bytree=0.9, random_state=42,
                         n_jobs=-1)
model.fit(X_tr, y_tr)
pred = model.predict(X_te)
mae = float(np.mean(np.abs(y_te - pred)))
rmse = float(np.sqrt(np.mean((y_te - pred) ** 2)))
mape = float(np.mean(np.abs((y_te - pred) / y_te)) * 100)
r2 = float(1 - np.sum((y_te - pred) ** 2) / np.sum((y_te - y_te.mean()) ** 2))
print(f'[GBDT 初筛] MAE={mae:.2f} | RMSE={rmse:.2f} | MAPE={mape:.2f}% | R²={r2:.4f}')

# SHAP（TreeExplainer，测试集抽样 3000 行控制耗时）
rng = np.random.RandomState(42)
idx = rng.choice(len(X_te), min(3000, len(X_te)), replace=False)
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_te[idx])

mean_abs = np.abs(shap_values).mean(axis=0)
imp = pd.DataFrame({'feature': feat_cols, 'shap_mean_abs': mean_abs,
                    'xgboost_gain': model.feature_importances_,
                    'group': [group_of.get(c, '?') for c in feat_cols]})
imp = imp.sort_values('shap_mean_abs', ascending=False).reset_index(drop=True)
imp.to_csv(f'{DATA}\\feature_importance.csv', index=False, encoding='utf-8')
print('\nSHAP 特征重要性 Top 15:')
print(imp.head(15).to_string(index=False))

# 图：SHAP summary bar（按组着色）
colors = {'A_日历': '#C00000', 'B_负荷动力学': '#1D4E89',
          'C_热力学': '#B26A00', 'D_气象外生': '#2E7D4F'}
fig, ax = plt.subplots(figsize=(9, 7))
top = imp.head(20)
bar_colors = [colors.get(g, '#888') for g in top['group']]
ax.barh(range(len(top))[::-1], top['shap_mean_abs'], color=bar_colors)
ax.set_yticks(range(len(top))[::-1])
ax.set_yticklabels(top['feature'], fontsize=10)
ax.set_xlabel('SHAP mean |value|')
ax.set_title('GBDT 特征重要性（SHAP，Top 20，按组着色）')
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=c, label=g) for g, c in colors.items()],
          loc='lower right', fontsize=9)
plt.tight_layout()
plt.savefig(f'{OUT}\\图-特征重要性-SHAP.png', dpi=150)
plt.close()
print(f'\n图已存: {OUT}\\图-特征重要性-SHAP.png')
