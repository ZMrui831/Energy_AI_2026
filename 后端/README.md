# 代码结构

## 数据管道
- s0_1_fetch_era5.py：从 Open-Meteo 拉取 ERA5 三城逐时气象
- s0_3_build_master.py：融合负荷与气象，生成 master_dataset 与验证图
- s1_1_build_features.py：构造 15 维训练特征矩阵

## 数字孪生
- s3_1_evolver.py：宏观因子驱动的参数演化调度器
- s3_2_dt_evolving.py：演化孪生引擎

## 模型训练
- train_qlstm.py：分位数 LSTM，命令行参数控制窗口与超参

## 复现
1. 准备 data/ 目录（continuous dataset.csv、era5_weather_2015_2020.csv、macro_panama.csv）
2. 依次运行 s0_1 → s0_3 → s1_1
3. 运行 train_qlstm.py，指定训练/测试窗口

## 补充实验（后端/补充实验/）
- `build_replay.py`：校验冻结的 19/20/22/23 号实验数据，并生成可选回放静态文件到 `data/webui_ready/`（支持 `--check` 模式）。
- `replay_peak20.py`：基于冻结的 19 号逐时预测复算并核对 20 号峰值校正结果（需要 NumPy、pandas、PyTorch、scikit-learn）。
- `ppt_cases/prepare_p13_data.py`：从 `data/dt_evo.csv` 与 `webui/cache/data.npz` 生成第 13 页 PPT 配对对照数据至 `data/ppt_cases/`。
- `experiments/`：包含 03（2019H2 归一化 CQR）及 19–23 号原始 Notebook、23 号第三方审核说明，以及对应 Python 实验模块（已将 `.py` 路径改为本地相对路径，`.ipynb` 保留原样）。
- 对应数据与冻结产物位于 `data/frozen/`（含 `audit_cqr/` 与 `audit_event_twin_6x6x9/`）、`data/ppt_cases/` 与 `data/webui_ready/`。
- 常用核对命令（在仓库根目录执行）：
  - `python 后端/补充实验/build_replay.py --check`
  - `python 后端/补充实验/replay_peak20.py`
