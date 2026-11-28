# macro-dsge 维护约定

给之后修改这个项目的 AI 和人看的规则。用户当前要求优先。

- 目标：以纽约联储 Model 1002 为基础，每天产出各主体变化的快照，由 `widget/` 里的 macOS 桌面小组件显示。小组件只读 `output/latest.json` 和 `output/status.json`，不要让小组件去跑模型或联网。
- 模型方程、参数、求解一律来自 DSGE.jl（`model/`，Julia 1.10 LTS：`julia +lts --project=model`），不在 Python 里重写模型。Python 只读取 `bundle/*.json`。
- `bundle@1` 和 `snapshot@1` 是对外契约。增加字段可以；改名、删字段或改单位时，要升级版本号并同步修改读取方。
- 改了模型、参数、观测变量或滤波器之后，必须跑 `uv run pytest -q` 和 `uv run python scripts/crosscheck_julia.py`（要求 MATCH）。
- 数据只用免费公开来源；没有任何 API key 时也必须能完整运行。可选的 key（FRED 实时版本、LLM 解读、Alpaca 行情）只通过 `secrets.py` 从环境变量或登录钥匙串读取，不写进项目文件、Git、plist、日志或报错信息（用 `scrub`）。LLM 的接口地址和模型名放在 `config/local.toml`（不进 Git）或 `LLM_BASE_URL`/`LLM_MODEL`。新序列登记在 `config/series.toml`，当季代理登记在 `config/proxies.toml`，并写明与纽约联储原数据的差别。
- 历史快照用 `data/vintages.py` 按当时能拿到的数据重建，不能用今天的数据冒充过去；近似处理要写进快照的 `build`。
- LLM（默认 DeepSeek，任意 OpenAI 兼容接口）只负责解读（`brief`），不参与模型计算。输入必须是结构化的（`brief.analysis_input`：模型结果、新数据、发布日历、行情、带 id 的新闻），输出的引用要经 `_validate` 核对，正文不能出现输入里没有的事件或数字。它或任何新闻、行情来源失败时，用规则生成的句子或跳过该来源，不能让整次运行失败。新增新闻源放在 `context.py`，只用公开 RSS 或已有 key 的 API。
- 主体指标定义在 `src/macro_dsge/agents.py`，必须是状态的线性组合（这样才能同时算出数值、标准差和冲击分解）。中文名称和解读写给非专业读者看。
- 稳态由参数决定，不随每日数据变化；不要把"相对稳态的偏离"说成"稳态变了"。
- 根目录的 `/data/`、`/output/`、`/logs/`、`widget/build/`、`config/local.toml` 不进 Git；`bundle/`、`model/Manifest.toml`、`launchd/`、`widget/` 源码、`results/backtest/`（`report.py` 复制的回测结果和参数版本，不含原始数据）进 Git。仓库是公开的：提交前确认没有 key、本机路径或个人信息。`src/macro_dsge/data/` 是代码，必须进 Git（`.gitignore` 只忽略根目录的 `/data/`）；提交前用 `git ls-files --others --ignored --exclude-standard` 看有没有代码被误忽略。
- 帮别人安装时：运行 `uv run macro-dsge keys` 看缺哪些 key，问用户要不要用自己的 FRED 和 LLM key；不要让用户把 key 贴进对话，把 README“给 AI agent 的提示”里的 `security add-generic-password … -w` 命令交给用户在自己的终端运行。
- 每日调度只有一个：launchd `com.zane.macro-dsge.daily`（`launchd/` 里的 plist 是模板，`scripts/schedule.sh install` 填入本机路径和 uv 位置；`install|uninstall|run|status|render` 管理），每天 06:30、10:30（纽约时间）和登录时运行 `macro-dsge update --quiet`。不要再加更高频的任务；改时间就改 plist 后重新 install。
- 小组件呈现的是 DSGE 的读数（`story`：相对稳态的位置、各主体按机制的状态与动向、主导冲击），不是数据表；GDP、PCE 等观测量只放在应用窗口里。新增主体或改动向措辞改 `story.py` 的 `AGENT_VIEWS`。
- 小组件只显示“今日”和“本周”的变化：今日 = 较前一份快照，本周 = 较 7 天前（或更早）最近的一份快照，读 `compare`、`watchlist`、`brief`。还要读 `output/status.json`，在上次运行失败或数据过期时提示，不要把旧数据当成今天的。
- 小组件用 `widget/build.sh` 以命令行工具编译（没有 Xcode）；不能用 SwiftUI 宏（`@State` 等），状态用 `ObservableObject`。改界面后先 `widget/build.sh preview` 看浅色、深色两种渲染，再 `install`。小组件沙盒只放开 `output/` 只读。扩展必须以 `-Xlinker -e -Xlinker _NSExtensionMain` 链接（Xcode 的做法），入口直接是 `main` 会在启动时崩，小组件就不会出现在图库里；装完查 `~/Library/Logs/DiagnosticReports/MacroWidget-*.ips` 有没有新崩溃。重装后必须结束旧的 `MacroWidget` 进程（`install` 已做）：旧进程报旧版本号，chronod 会拒收它的渲染（`Bundle version did not match`），桌面上的小组件就是一片空白；排查时用 `log stream` 看 NotificationCenter 是否 `Content load successful`。
- 下载失败时沿用缓存并记入快照的 `data.fetch_failures`；整次运行失败时 `latest.json` 不变，`status.json` 记录错误。
- 美股回测（`src/macro_dsge/backtest/`，`docs/backtest.md`）：任何特征都只能用决策日已公布的数据（`backtest/pit.py`，ALFRED 全量版本；没有版本记录的日期报错，不做近似）和此前估计的参数版本（`backtest/params.py`）。不要用 `bundle/m1002_ss10.json` 的自带参数做回测，它是用后来的数据估计的。`config/backtest.toml` 是预先登记的设定，改它要在报告里说明并重新计数变体。国债回测同理，设定在 `config/bond_backtest.toml`。`config/proxies.toml` 里只给每日运行用的选项（`rest`、`bridge`）由 `backtest/pit.py` 的 `backtest_proxy_config` 去掉；新增这类选项要加进 `LIVE_ONLY_PROXY_OPTIONS`，并确认回测特征与 `data/backtest/features.csv` 一致。改动滚动训练或时点数据后跑 `uv run --group backtest pytest -q tests/test_backtest.py tests/test_bond_backtest.py`。新的检验先跑功效测试（`backtest/power.py`、`bond.py --power`），确认设计能检出现实大小的信号；看过结果后不要再改设定，要改就另起一份登记并计入变体数。并行跑安慰剂时每个进程只用 1 个线程（`threadpool_limits(1)`），否则树模型会让机器超负荷。
- “模型有什么用”的四级检验（`backtest/origins.py`、`forecast.py`、`states.py`、`longsample.py`，`docs/dsge_value.md`）：设定在 `config/dsge_value.toml`，规则同上。季度信息集只用完整季度的官方数据（`origins.quarterly_data`），不要混进当季代理。预测回归的变量很持续，显著性用 `longsample.amihud_hurvich`，不要用普通 t 值；新增检验统计量先用 `longsample.py --size` 那样的模拟确认实际水平。改动后跑 `uv run --group backtest pytest -q tests/test_dsge_value.py`。报告里看了结果之后补的描述要标明“事后补充”，不能写成检验。
