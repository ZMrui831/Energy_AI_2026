# 城市脉搏 WebUI 补充实验交接

> **合并后路径说明（2026-12-01）**：本增量包已按目录归类合并至当前交接仓库，且**未改动 `webui/` 及原 V5 数据**：
> - 冻结实验产物：`data/frozen/`（与 `source_manifest.json` SHA-256 保持逐字节一致）
> - PPT 样例数据：`data/ppt_cases/`
> - 可选 WebUI 回放数据：`data/webui_ready/`
> - 补充实验代码与说明：`后端/补充实验/`（`.py` 脚本已改为本地相对路径，`.ipynb` 保留原样）
> - 在仓库根目录执行核对命令：`python 后端/补充实验/build_replay.py --check`、`python 后端/补充实验/replay_peak20.py`

这份增量包与 2026-11-27 的 WebUI 交接包配套。建议将 `webui_ready/` 作为可选的「负荷变化期历史回放」数据源。目录中的 `menu_default_enabled` 设为 `false`，实际是否显示由同学在 WebUI 中控制。答辩可继续展示原系统功能，另用 PPT 汇报补充实验。

## 给开发同学

| 对应 PPT | 文件 | 接入方式 |
| --- | --- | --- |
| 第 10 页 · 分位数与校准示例 | `ppt_cases/实际绘图数据-20191002-1008.csv` | 读取 168 小时的 `y`、`q50`、`L_cqr`、`U_cqr`。标为 2019H2 独立复核示例。 |
| 第 13 页 · 孪生先验与情景干预 | `ppt_cases/dt24_72h.csv`、`cooling_paired_day.csv`、`paired_data.json` | 分别画 72 小时的孪生原曲线与 24 小时滚动均值、同日 26°C 与 27°C 制冷阈值的模拟负荷对照。两者均从 V5 数据派生，与峰值回放独立。 |
| 第 14 页 · 负荷变化期峰值预测 | `webui_ready/replay_hourly.csv`、`replay_summary.json` | 用 `actual_mw` 对照 `no_twin_mw`、`service_twin_mw` 与 `peak20_mw`。PPT 示例选 4 月 16–17 日，汇总用完整 48 天。 |
| 第 15 页 · 逐时备用 | 同上，加 `webui_ready/reserve_daily.csv` | 供给线用 `A_supply_mw`、`B_supply_mw`、`C_supply_mw`；备用量用 `uniform_reserve_mw`、`interval_reserve_mw`。PPT 示例为 5 月 5 日。 |

- 接入文件采用 UTF-8，字段名带 `_mw` 为功率，`_mwh` 为每小时模拟缺口汇总的电量，`_mw_h` 为备用容量时数。
- 主窗口为 **2020-03-26 00:00 至 2020-05-12 23:00，共 1,152 小时**。时间戳为源数据钟点，按这些钟点显示，避免浏览器按当前时区转换。若入库，建议用「实验 ID＋时间戳」作键，并给回放单独的路由或数据命名空间。
- A 为无孪生点预测＋均匀备用。B 为行为孪生与峰值校正＋均匀备用。C 使用与 B 完全相同的点预测，备用依照校准上界逐时分配。A→B 包含两项改动，B→C 才是同点预测下的备用分配对照。
- 画双侧区间用 `central_lower_mw` 与 `central_upper_mw`。画单侧校准上界用 `calibrated_upper_mw`；原生上侧分位为 `q90_raw_mw`。单侧区间覆盖、双侧区间覆盖、加备用后的模拟供给覆盖各有自己的判定式。
- WebUI 原缓存的 `predictions_2020H1.csv`、`final_results_v3.csv` 与 `meta.json` 属原系统链路。峰值回放用独立的 `replay_summary.json`，避免把其中的 48 天指标拼进 V5 四窗口成绩。旧总览如果显示了由广播计算得到的约 90.5%，该项不应当作为有效覆盖率展示。
- 21 号为残差区间及阈值提醒的开发参考，提醒评价窗短于完整 48 天。22 号为原生 LSTM 分位数检验。两者保留原表和代码，不进入主回放摘要。

## 核对数字

| 48 天回放指标 | A 无孪生 | 19 号孪生参考 | 20 号孪生＋峰值校正 |
| --- | ---: | ---: | ---: |
| MAPE | 2.660% | 2.446% | 2.254% |
| 日峰值大小 MAE（MW） | 20.89 | 17.10 | 12.05 |
| 实测峰时 MAE（MW） | 38.75 | 32.73 | 18.91 |
| 近峰 MAE（MW） | 31.83 | 28.99 | 21.06 |
| 峰值时刻平均偏差（h） | 4.13 | 4.17 | 2.56 |

| 每日等量备用回放 | A | B | C |
| --- | ---: | ---: | ---: |
| 模拟供给覆盖率 | 73.35% | 82.73% | 91.75% |
| 缺口小时 | 307 | 199 | 95 |
| 累计模拟缺口（MWh） | 4,166.28 | 2,147.61 | 866.00 |
| 最大逐小时缺口（MW） | 47.87 | 40.70 | 33.99 |

23 号完整窗口的校准单侧覆盖为 **91.75%（1,057/1,152）**，校准双侧覆盖为 **90.97%（1,048/1,152）**。每日同预算基准使用当日全部预测评分做事后配平，预算总计约 **28,926.25 MW·h**。显示「历史回放／模拟缺口」可准确表达这些指标；方案的实时可执行性需结合真实调度约束另行验证。

## 代码和可复核范围

```powershell
python code/build_replay.py --check
python code/build_replay.py --output .\rebuilt_webui_data
python code/replay_peak20.py
```

- 前两条只需 Python 3.10+ 标准库。从冻结的 19、20、22、23 号数据核对逐时对齐、峰值指标、区间覆盖、每日预算与缺口。第三条需要 NumPy、pandas、PyTorch、scikit-learn，使用冻结的 19 号逐时预测复算 20 号，默认只核对数据。
- `code/experiments/` 提供原始 19–23 号 Notebook、2019H2 独立 CQR Notebook、上游脚本及 23 号审核说明。原 Notebook 保有实验电脑的路径设定。重跑前，把 `CODE` 指到解压后的 `code/experiments/`，把 `audit_event_twin_6x6x9` 的实验路径指到本包 `frozen/audit_event_twin_6x6x9/`，并把结果写到新的输出目录。19、22、23 号做模型推理还需要完整 V5 的 `feature_matrix.csv`、`dt_evo.csv`、`master_dataset.csv`、`macro_panama.csv`，这些已在旧交接包里。上游 Python 模块里同样要更新 `ROOT`、`DATA`、`ENGINE`、`EVOLVER` 及 `default_config()` 路径。冻结检查点和复现所需的 18 号逐时参考已随包提供。检查点可供实验复核，WebUI 展示使用已生成的历史回放文件即可。
- `frozen/` 里的源表逐字节保留，`source_manifest.json` 记录来源和 SHA-256。23 号原 `覆盖率.csv` 第一行的「平均上侧裕度」以 20 号点预测为参照。若要报原生分位差，直接用 `q90_raw_mw − q50_raw_mw` 逐时取均值，约 24.17 MW。
