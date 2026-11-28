# “DSGE 到底有什么用”的结果快照

[`docs/dsge_value.md`](../../docs/dsge_value.md) 报告的四级检验，2026-11-27 运行，设定哈希 `a8049f4551f3`（各 JSON 的 `config_hash`）。由 `uv run --group backtest python -m macro_dsge.backtest.value_report` 从 `data/backtest/value/` 复制过来。

| 文件 | 内容 |
|---|---|
| `forecast_results.json` | 一、预测比较：各目标、各期限的 RMSE、平均误差、与基准之比、Diebold–Mariano 检验；首次公布值和最新数据两种口径；去掉疫情季度、分段；8 个主要检验的 Holm 校正 |
| `forecasts.csv` | 每个时点、每个模型的预测值（年化 %）。`set` 为 `same_info`（季度信息集）或 `spf`（每日口径与 SPF） |
| `states_results.json` | 二、实时估计与事后估计的比较；三、模型推断的 TFP 与 Fernald 序列的相关 |
| `reliability_series.csv` | 各状态的实时、准实时、事后估计（2000Q4–2023Q4） |
| `returns_results.json` | 四、新样本的预测回归和实时样本的择时结果 |
| `returns_quarterly.csv` | 每个决策季度各变体的超额收益（`:strategy`）、预测（`:pred`）、持仓（`:weight`） |
| `returns_power.json`、`returns_size.json` | 先于结果运行的功效测试；三种预测回归检验在模拟数据上的实际水平 |
| `origins_meta.json` | 每个时点用的参数版本、对数似然、人口增长假设、当时最新的 GDP 季度 |

没有包含的：
- 实际值（由 ALFRED 实时数据算出的 GDP 增长和核心 PCE 通胀）和状态路径：用 `backtest.origins` 重新生成。
- Fernald 的 TFP 序列：从旧金山联储下载。
