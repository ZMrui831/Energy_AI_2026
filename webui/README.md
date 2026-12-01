# 城市脉搏 WebUI

《城市脉搏：数字孪生与分位数深度学习融合的电力负荷预测系统》竞赛演示端。

## 数据口径

- 地域：巴拿马，时区 UTC-05:00。
- 负荷：CND 国家负荷调度中心，2015-01-03 至 2020-06-27，48,048 条小时级记录。
- 数据发布：Mendeley Data，DOI `10.17632/byx7sztj59.1`。
- 气象：ECMWF ERA5 再分析，三城 Tocumen / Santiago / David；用于数字孪生与模拟，不进入 LSTM。
- 预测曲线：`cache/predictions_2020H1.csv`，前端使用 `y + q50_corr + L_new/U_new`。
- 演化孪生：`cache/dt_evo.csv`，按时间戳与主数据对齐。
- 最终权重：`../models/v3_deploy.pth`，每时间步 17 维输入、hidden 96，缩放参数随权重打包。

## 指标口径

- 无孪生 MAPE 四窗口均值：1.470%。
- 演化孪生 MAPE 四窗口均值：1.367%。
- q0.1–q0.9 区间覆盖率：约 90%，四窗口实测 88.9%–91.6%。
- 2020H1 窗口 MAPE：1.846%。
- 静态/演化孪生相关性：0.5054 / 0.5476。
- 空调 +1°C：全年 32.1 MW / 12.5%，高温季 42.5 MW / 15.6%。

> 数据剖面模拟结果，不代表真实城市节能结论。

XGBoost 基准 MAPE 为 1.53%，与本工作点预测表现相当；本工作额外提供校准区间和孪生解释。

## 启动

Windows 可双击 `start.bat`，或在 `webui` 目录运行：

```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8001
```

访问 `http://127.0.0.1:8001`。主要接口：`/api/metrics`、`/api/predict`、`/api/dt`、`/api/simulate`、`/api/chat`、`/api/agent`。

页面共五部分：系统总览、负荷预测、数字孪生、干预模拟和 AI 助手。前端依赖均已本地化，断网仍可运行核心功能。
