# 回测结果快照

[`docs/backtest.md`](../../docs/backtest.md) 里报告的股票回测，复查修正后的第二轮（2026-11-26，设定哈希 `b88ae01074af`，见 `summary.json` 的 `config_hash`）。由 `uv run --group backtest python -m macro_dsge.backtest.report` 从 `data/backtest/` 复制过来。国债回测在 [`bond/`](bond/)，见 [`docs/bond_backtest.md`](../../docs/bond_backtest.md)。

| 文件 | 内容 |
|---|---|
| `summary.json` | 6 个变体和 4 个基准的全部统计：收益、波动、夏普、回撤、相对基准、自助法、Deflated Sharpe、样本外 R²、Clark–West、分段、安慰剂分位数、每年重训的样本内 R² |
| `monthly.csv` | 每个决策日（月末）各策略下个月的超额收益；`:weight` 是择时持仓，`:pred` 是模型预测 |
| `placebo_timing.csv`、`placebo_rotation.csv` | 200 次安慰剂的年化信息比率 |
| `importance_*.csv` | 随机森林特征重要性（各年平均） |
| `weights_rotation_*.csv` | 行业轮动每月的持仓 |
| `params/mode_YYYY-MM-DD.json` | 26 个年度参数版本：只用当天能拿到的数据估计的后验众数，含对数后验、是否收敛 |
| `params/first_vintage_starts.json`、`mean_*.json`、`draw*_*.json` | 第一个版本从先验均值和 3 个先验抽样出发的估计，以及选中的起点 |
| `params/mode_2003-12-31.truncated-vintage.json` | 第一轮里用残缺数据估计、没有收敛的 2003 年版本（已被替换，留作记录） |
| `power.json` | 功效测试：加入已知强度的合成信号后，设计能否检出 |
| `run1/` | 第一轮（修正前）的 `summary.json`、`monthly.csv` |
| `bond/` | 国债回测：`summary.json`、`monthly.csv`、两个 DSGE 变体的安慰剂、`power.json` |

没有包含的：
- 原始数据和时点数据（ALFRED、French 数据库等）：部分来源不允许转发，用 `ensure_full_vintages` 和 `load_returns` 自己下载。
- 每月特征 `features.csv`：其中包含原始宏观数据。
- 26 个模型包：用 `julia +lts --project=model model/export_bundle.jl ss10 params/mode_….json out.json` 可以从众数重建。
