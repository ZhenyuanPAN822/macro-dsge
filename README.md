# macro-dsge：纽约联储 DSGE 模型的每日主体读数

以纽约联储 DSGE **Model 1002**（subspec `ss10`）为核心，每天用最新的公开数据跑一遍卡尔曼滤波和平滑，把模型状态翻译成"家庭、厂商、企业融资、央行、政府、技术、长期锚"各主体今天在做什么、和上次比怎么变。输出是一份 JSON 快照，桌面小组件（`widget/`）直接读取它，只显示今日和本周的涨跌。

Model 1002 = Smets-Wouters 核心 + BGG 金融加速器（企业家、净值、信用利差）+ 随时间变化的通胀目标 + 前瞻指引（6 期预期货币政策冲击）。模型方程、参数和求解全部来自纽约联储官方的 DSGE.jl，本项目不重写模型。

还附带两组严格的实时检验（时点数据、按年重估参数、预先登记）：
- [这个模型到底有什么用](#这个模型到底有什么用)：它能预测利率，通胀预测与最好的简单方法持平，不能预测 GDP；“变化”的读数可靠，“水平”的读数不可靠。
- [美股与国债回测](#美股与国债回测)：没有找到可以交易的信号。

*English: a daily reading of the New York Fed DSGE model (Model 1002, via DSGE.jl) for each sector of the economy, shown in a macOS desktop widget, plus point-in-time, pre-registered real-time tests of what the model is good for: it forecasts the policy rate, ties simple benchmarks on core inflation, fails on GDP growth, and gives no tradable signal for US stocks or Treasuries. Docs are in Chinese; AI agents setting this up should follow [安装](#安装给人和-ai-agent).*

## 安装（给人和 AI agent）

需要：Apple 芯片的 Mac，macOS 14 以上；[Homebrew](https://brew.sh)；`brew install uv`；Xcode 命令行工具（`xcode-select --install`，编译小组件用，不需要完整 Xcode）。只有重新导出模型包、重估参数或跑回测时才需要 Julia（`brew install juliaup && juliaup add lts`）。

```bash
git clone <本仓库地址> macro-dsge && cd macro-dsge
uv sync
uv run macro-dsge update          # 第一次运行：下载数据、跑模型、写快照（几分钟）
widget/build.sh install           # 安装桌面小组件；之后在桌面“编辑小组件”里添加 MacroDSGE
scripts/schedule.sh install       # 每天自动更新
uv run macro-dsge keys            # 查看哪些 API key 已设置（不显示 key 本身）
```

没有任何 API key 也能完整运行。有了 key 会更好：

| key | 去哪申请 | 用来做什么 | 没有时 |
|---|---|---|---|
| FRED API key | [fred.stlouisfed.org](https://fred.stlouisfed.org/docs/api/api_key.html)，免费 | 实时版本记录（回补历史、回测）和发布日历 | 回补用近似规则；回测跑不了 |
| LLM API key | 任意 OpenAI 兼容的 `/chat/completions` 接口（DeepSeek、OpenAI、OpenRouter 和多数大模型的兼容模式），需支持 `response_format: json_object` | 每日解读（小组件里那句话和展开的解释） | 用规则生成的一句话 |
| Alpaca（可选） | [alpaca.markets](https://alpaca.markets) 免费账户 | 解读里的市场涨跌 | 不提市场 |

### 给 AI agent 的提示

如果你是帮用户安装这个项目的 AI agent：

1. 装好后运行 `uv run macro-dsge keys`，告诉用户哪些 key 没设置、各自有什么用，问他们要不要用自己的 FRED key 和 LLM key。用户不想设置就跳过，项目照样能跑。
2. **不要让用户把 key 粘贴到对话里，也不要把 key 写进任何文件、命令参数或日志。** 把下面的命令给用户，让他们在自己的终端里运行；`-w` 放在最后、不带值，`security` 会提示输入，key 不会进 shell 历史：
   ```bash
   security add-generic-password -U -a "$USER" -s macro-dsge.fred-api-key -w
   security add-generic-password -U -a "$USER" -s macro-dsge.llm-api-key -w
   ```
3. LLM 不是 DeepSeek 时，问清服务商的接口地址和模型名，写进 `config/local.toml`（已在 `.gitignore` 里，不进 Git；这里只放地址和模型名，不放 key）：
   ```toml
   [llm]
   base_url = "https://api.openai.com/v1"   # 会自动加上 /chat/completions
   model = "<服务商的模型名>"                # 用户选的模型
   timeout = 240                             # 秒，可省略
   ```
   用 DeepSeek 时不用写这个文件：默认先用 `deepseek-v4-pro`，失败再用 `deepseek-flash`。
4. 再运行 `uv run macro-dsge keys` 确认，然后 `uv run macro-dsge update --quiet`，输出里 `brief=` 后面应是 `llm:模型名` 或 `deepseek:模型名`，而不是 `rules`；带 `(error)` 时原因在 `output/latest.json` 的 `brief.error`。
5. 不要把 `data/`、`output/`、`logs/`、`config/local.toml` 提交到 Git。

在 CI 或临时环境里也可以用环境变量代替钥匙串：`FRED_API_KEY`、`LLM_API_KEY`、`LLM_BASE_URL`、`LLM_MODEL`。launchd 定时任务不会继承 shell 的环境变量，所以本机长期使用请放钥匙串。

## 快速使用

```bash
uv run macro-dsge update            # 下载数据、跑模型、写今天的快照并打印今日/本周变化
uv run macro-dsge update --as-of 2026-11-24 --no-fetch   # 指定日期、用已下载的数据
uv run macro-dsge show              # 打印最近一次快照
uv run macro-dsge backfill --days 56 --rebuild   # 按当时能拿到的数据重建过去 56 天的快照
widget/build.sh install             # 编译并安装桌面小组件（只需命令行工具，不需要 Xcode）
uv run pytest -q                    # 单元测试
uv run python scripts/crosscheck_julia.py                # 与 DSGE.jl 逐项对账（约 1 分钟）
```

快照写到 `output/snapshots/YYYY-MM-DD.json`，最新一份同时复制为 `output/latest.json`。

## 每日自动更新

```bash
scripts/schedule.sh install     # 安装 launchd 任务（安装时先跑一次）
scripts/schedule.sh status      # 看上次运行是否成功
scripts/schedule.sh run         # 立刻手动触发一次
scripts/schedule.sh uninstall   # 停用
```

任务 `com.zane.macro-dsge.daily` 每天 06:30、10:30（纽约时间）和每次登录时运行 `macro-dsge update --quiet`。06:30 那次能拿到前一天的利率和收益率；10:30 那次能补上当天 8:30 公布的就业、PCE、GDP 等数据。Mac 睡眠时错过的时间点，唤醒后会补跑；运行前会先等网络就绪（最多 3 分钟）。数据从公开下载地址获取；钥匙串里有 FRED 和 LLM 的 API key 时，还会用它们补建历史和写一段解读（见下文），没有也能运行。

- 每次运行结果都写入 `output/status.json`（`ok`、`error`、`latest_snapshot`、`fetch_failures`），日志在 `logs/daily.log`。
- 某个文件下载失败时，沿用上次下载的缓存，并记入快照的 `data.fetch_failures`。同一网站连续失败两次后，这次运行不再请求该网站。
- 同一天运行多次时，覆盖当天的快照；“今日”的变化始终是相对前一天的最后一版。
- 每次运行前先检查过去 8 天的快照，缺了的（Mac 关机、刚安装）按当时的数据补上，所以“今日”“本周”总有真实的对比对象。
- 运行结束后通知桌面小组件刷新；小组件自己也每 30 分钟重读一次文件。

### 历史回补（按当时能拿到的数据）

“本周”不用等攒够一周：过去每一天的快照，都可以用那天实际能看到的数据重建，就像股票的周线可以从历史行情直接算出来。

- **FRED 序列（21 条，含 GDP、PCE、就业、利率、GDPNow）**：用 FRED API 的实时版本记录（ALFRED）。每个数值首次公布的日期和每次修订都有记录，所以“某天能看到什么”是精确的。例如 10 月核心 PCE 在 2026-11-25 公布，11-24 的快照里就没有它。
- **GSW 收益率曲线**：只有最新文件，按“观测日后 3 个工作日才能看到”处理。
- **SPF 通胀预期**：按每季第二个月 15 日左右公布处理。
- **Fernald TFP**：按文件里的生成日期，之前的日子去掉最近一季。
- 这三个来源的旧数值如果后来被修订，无法还原。快照的 `build` 字段写明这一天是怎么建的（`mode`：`live` 定时运行 / `backfill` 回补；`exact` 与 `approximate` 列出各序列）。
- 没有 FRED API key 时，FRED 序列退回为“观测日早于当天”，会混入之后才公布的数据，`build.fred_exact` 为假；之后有了 key，再运行时会自动重建这些天。

### 今日与本周

- **今日**：与该日期之前最近一份快照比较。
- **本周**：与 7 天前或更早的最近一份快照比较。历史不满一周时，用最早的一份，`compare.week.days` 会写明实际相隔几天。
- 变化单位都是百分点。对比日落在上一季度时，`quarter_changed` 为真：这时模型估计的已经是新一季，变化里含换季的影响。
- 利率、利差每天都会传进模型（见下面“当季代理”）：一般交易日里金融、长期锚、家庭这几个和市场利率相连的部门会动；厂商、供给、外需主要在公布就业、PCE、GDP 或 GDPNow 的日子动。周末、节假日和 FRED 没发新数据的日子（感恩节那周常见）显示“基本不变”是正常的。
- 2026-11-27 之前，当季利率只用季内至今的均值，一天的新数据只占几十分之一，结果几乎每天都“基本不变”（10-28 至 11-24 的 20 个工作日里有 18 天七个部门全都不变；改后只剩 4 天，都是没有新数据的日子）。旧快照留在本机 `output/archive/`，最近 30 天已按新做法从当时的数据重建。

## 桌面小组件

`widget/` 是一个很小的 macOS 应用 `MacroDSGE.app`（显示名“宏观”），里面带一个 WidgetKit 小组件，样式按 Apple 原生小组件的规范来做（系统字体、等宽数字、浅色/深色自动切换）。

```bash
widget/build.sh install     # 编译、签名（仅本机）、装到 ~/Applications 并注册
widget/build.sh preview     # 不安装，把小组件渲染成 widget/build/preview-*.png 看效果
widget/build.sh uninstall   # 删除应用（桌面上的小组件会一起消失）
```

添加到桌面：右键桌面空白处 →“编辑小组件…”→ 搜索“宏观”→ 选小号或中号拖到桌面。

应用里有两个小组件，可以并排放。它们显示的是 DSGE 模型怎么理解经济，不是数据本身：

- **宏观 · DSGE**（小、中、大三种尺寸）：
  - 经济相对稳态的位置：产出缺口，以及 Y、C、I、K、L、w 偏离稳态增长路径多少。
  - 各主体在做什么：按各自的机制读出状态和动向。家庭看欧拉方程（实际利率与自然利率之差，决定储蓄还是消费），厂商看菲利普斯曲线（加成和成本，决定提价），金融看金融加速器（企业净值和杠杆），央行看泰勒规则（实际利率偏离规则多少），还有外生需求、供给（生产率）和长期锚。每个主体有今日、本周两个箭头，粗箭头表示变化超过半个标准差。
  - 主导冲击：由冲击分解得出今天主要是哪种冲击在推动，以及它对通胀、产出缺口、利率的影响。
  - 小号显示位置、主导冲击和今天动得最多的 3 个主体；中号显示 6 个主体和主导冲击；大号全部显示，并附当天解读。
- **宏观解读**：LLM 按“新数据或新闻 → 模型认为是哪种冲击 → 各主体按机制怎么反应”写一两句话，中号另有两个主体的原因。

这些读数由 `src/macro_dsge/story.py` 从快照里算出（快照的 `story` 字段），不经过大模型。GDP、核心 PCE 等观测量的估计值放在点开后的窗口里。
- 箭头跟随每个主体的关键量：红色为上升、绿色为下降（与国内行情软件一致；想反过来，改 `widget/Sources/Shared/MacroViews.swift` 里的 `MacroStyle.up/down`）。
- 上次运行失败，或数据停在两天前（或前一天 11 点后仍未更新）时，底部显示橙色提示，不会把旧数据当成今天的。
- 点任一小组件会打开应用窗口，相当于“展开”：经济位置和稳态偏离、今日与本周的主导冲击、各主体的状态与机制说明、完整解读（各主体的原因、参考新闻链接）、模型估计的观测量、市场涨跌、今日新数据，以及“立即更新”按钮（触发每日任务）。
- 小组件在沙盒里运行，只能读 `output/` 这一个文件夹（编译时写进 entitlements）。项目必须放在用户主目录下。
- 这台 Mac 没有 Xcode，所以用命令行工具的 `swiftc` 直接编译、手动组装应用包、临时签名（ad hoc）。命令行工具缺少 SwiftUI 的宏插件，代码里不能用 `@State`，应用窗口改用 `ObservableObject`。

## 每日解读（LLM + 新闻）

每次定时运行后，LLM（默认 DeepSeek，可换成任意 OpenAI 兼容接口，见[安装](#安装给人和-ai-agent)）解释“今天模型读数为什么这样变”，结果写进快照的 `brief`，由“宏观解读”小组件显示。

给 LLM 的是结构化输入（`brief.analysis_input`），不是一段自由文字：

| 部分 | 内容 | 来源 |
|---|---|---|
| story | DSGE 读数：相对稳态的位置、各主体的机制/状态/动向、主导冲击（解读的主线） | 本模型 |
| model | 8 个指标的今日/本周变化、标准差倍数；更细的冲击分解；各主体变化 | 本模型 |
| data | 今日、本周有新值的输入序列（旧值→新值）；当天和前一天公布的重要官方数据 | 本模型；FRED 发布日历 |
| markets | 美股、长期美债、高收益债、美元、黄金、原油 ETF 的日涨跌和周涨跌 | Alpaca 行情（IEX） |
| news | 最近 36 小时最多 45 条宏观新闻（标题、摘要、时间、来源），路透、彭博、CNBC 等主流媒体优先 | Google News 宏观主题搜索、CNBC Economy、美联储新闻稿和讲话（RSS） |

- 输出：`headline`（一句标题）、`detail`（一两句，小组件显示）、`explain`（四到七句，点开后显示）、`agents`（最多 4 个主体的动向和按机制的原因）、`sources`（引用到的新闻，含链接）。
- 提示词要求：以 `story` 为主线，按“新数据或新闻 → 哪种冲击 → 各主体按机制的反应 → 相对稳态的位置”来讲，不把数据罗列当解读；冲击的来源优先用新公布的数据，其次用新闻；只能用输入里的信息，找不到原因就直说；模型的变化和市场涨跌分开讲；不给投资建议。
- 引用会被核对：新闻 id、`data:序列`、`release:发布名` 必须在输入里，否则丢掉。
- 默认先用 `deepseek-v4-pro`（约 1 分钟），失败再用 `deepseek-flash`；设置了 `LLM_MODEL` 或 `config/local.toml` 时只用那一个模型。都失败时用规则生成的一句话，并在 `brief.error` 里记原因。每天 2～3 次调用。
- 每次运行收集的新闻、发布日历和行情存在 `data/raw/context/YYYY-MM-DD.json`，方便事后核对。
- 回补的历史快照不调用 LLM，只用规则生成的一句话。

## API 密钥

密钥只放在 macOS 登录钥匙串（或同名环境变量），不进项目文件、Git、launchd plist 和日志：

| 用途 | 钥匙串服务名 | 环境变量 | 没有时 |
|---|---|---|---|
| FRED 实时版本记录、发布日历 | `macro-dsge.fred-api-key` | `FRED_API_KEY` | 回补改用近似规则；解读里没有发布日历；回测跑不了 |
| LLM 每日解读（任意 OpenAI 兼容接口） | `macro-dsge.llm-api-key` | `LLM_API_KEY` | 用下面的 DeepSeek key |
| DeepSeek 每日解读（没有 LLM key 时） | `macro-dsge.deepseek-api-key` | `DEEPSEEK_API_KEY` | 改用规则生成的一句话 |
| Alpaca 行情 | `macro-dsge.alpaca-key-id`、`macro-dsge.alpaca-secret-key` | `APCA_API_KEY_ID`、`APCA_API_SECRET_KEY` | 解读里没有市场涨跌 |

```bash
security add-generic-password -U -a "$USER" -s macro-dsge.fred-api-key -w       # 回车后粘贴 key
security delete-generic-password -s macro-dsge.llm-api-key                      # 删除
uv run macro-dsge keys                                                          # 查看哪些已设置
```

LLM 的接口地址和模型名（不是 key）放在 `config/local.toml` 的 `[llm]` 里，或环境变量 `LLM_BASE_URL`、`LLM_MODEL`，见[安装](#安装给人和-ai-agent)。

发给 LLM 的只有模型输出、公开数据和新闻标题，没有个人信息。

## 结构

```
model/                 Julia（只在模型或参数变化时运行）
  export_bundle.jl     用 DSGE.jl 构建并求解 Model 1002，导出 bundle JSON
  check_likelihood.jl  用 DSGE.jl 自己的滤波/平滑跑同一份数据，供对账
  Project.toml / Manifest.toml   固定 DSGE.jl 及依赖的版本（Julia 1.10 LTS）
bundle/m1002_ss10.json 模型包：各期系统矩阵、状态/冲击/观测名、参数、稳态（入库）
config/series.toml     原始数据清单：每条序列的来源、频率、对应纽约联储原代码
config/proxies.toml    当季代理（混频输入）：日度/月度数据怎样估计未公布的季度
src/macro_dsge/
  data/sources.py      下载与解析（FRED、费城联储 SPF、美联储 GSW、旧金山联储 Fernald）
  data/observables.py  原始数据 → 模型观测变量（逐条对照 DSGE.jl 的转换）
  data/proxies.py      当季代理与历史回测误差
  kalman.py            卡尔曼滤波 + Durbin-Koopman 平滑（支持缺失值、分期系统）
  bundle.py            读取模型包
  agents.py            主体与指标定义、冲击分组、冲击分解
  data/vintages.py     按当时公布情况重建历史数据（FRED 实时版本 + 其他来源的公布规则）
  snapshot.py          生成快照 JSON 与文字摘要
  story.py             小组件显示的 DSGE 读数：相对稳态的位置、各主体动向、主导冲击
  brief.py             每日解读：结构化输入 → LLM（OpenAI 兼容）→ 核对引用（失败时按规则）
  context.py           解读用的新闻（RSS）、发布日历（FRED）、行情（Alpaca）
  secrets.py           从钥匙串或环境变量读 API key
  cli.py               命令行入口（update / backfill / show / keys）
  backtest/            美股回测（见 docs/backtest.md）：pit.py 时点数据、params.py 按年重估参数、
                       features.py 月度特征、ml.py 滚动训练、evaluate.py 组合与检验、run.py、report.py、
                       power.py 功效测试、bond.py 国债回测
config/backtest.toml   股票回测的预先登记设定
config/bond_backtest.toml  国债回测的预先登记设定
config/local.toml      本机设置（LLM 地址和模型名），不进 Git
results/backtest/      回测结果快照：汇总统计、每月收益、安慰剂、26 个年度参数版本（入库）
results/dsge_value/    “模型有什么用”四级检验的结果快照（入库）
docs/backtest.md       股票回测报告；docs/bond_backtest.md 国债回测报告；docs/backtest/ 是图
docs/dsge_value.md     四级检验报告（预测、实时估计、冲击验证、资产）；docs/dsge_value/ 是图
model/estimate_mode.jl 用给定数据估计后验众数（回测的参数版本）
widget/                桌面小组件与应用（Swift）
  Sources/Shared/      读快照、格式化、小组件界面
  Sources/Widget/      WidgetKit 扩展
  Sources/App/         容器应用：--reload-widgets 刷新小组件；平时打开完整读数窗口
  tools/               图标生成、预览渲染
  build.sh             编译、签名、安装
scripts/crosscheck_julia.py  Python 与 DSGE.jl 对账
scripts/schedule.sh    安装/停用/触发每日 launchd 任务
launchd/com.zane.macro-dsge.daily.plist  每日任务模板（schedule.sh 安装时填入本机路径）
```

分工：模型核心用纽约联储的 Julia 代码，保证方程和参数与官方一致；每天运行的部分只用 Python（numpy/scipy/pandas），不需要启动 Julia，速度快，也更容易接到插件上。两边通过 `bundle/*.json` 交接。

## 已验证的内容

- **Python 与 DSGE.jl 一致**：同一份 1959Q3–2026Q4 数据（270 个季度），对数似然相差 2.6e-9，平滑后的全部 84 个状态最大相差 2e-11，平滑冲击相差 1e-15。
- **滤波器本身**：在带缺失值、中途换系统矩阵的随机模型上，与精确的联合正态条件分布对比，误差小于 1e-9。
- **数据转换**：对构造的恒定增长数据，各观测变量都落在理论值上；GSW 的 Svensson 公式能复现美联储公布的 2 年、10 年零息收益率。
- **快照**：每个指标的冲击贡献之和加常数等于指标值；输出 JSON 不含 NaN。

## 输入数据

全部免费公开。下载当前数据不需要 API key；FRED API key 只用于按历史版本回补。

| 观测变量 | 来源 | 与纽约联储的差别 |
|---|---|---|
| 人均实际 GDP / GDI / 消费 / 投资增长 | FRED：GDP、GDI、PCE、FPI、GDPDEF、CNP16OV | 相同（人口做 HP 滤波） |
| 人均工时 | FRED：AWHNONAG × CE16OV | 相同 |
| 实际工资增长 | FRED：COMPNFB / GDPDEF | 相同 |
| GDP 平减指数、核心 PCE 通胀 | FRED：GDPDEF、PCEPILFE | 相同 |
| 联邦基金利率 | FRED：DFF | 相同 |
| 信用利差 | FRED：BAA − GS10 | 纽约联储 2016Q4 起改接 ICE BBB 序列，但 FRED 只公开该序列最近 3 年，这里全程用穆迪 Baa |
| 10 年通胀预期 | 费城联储 SPF CPI10 − 0.5 | 纽约联储用 Haver 拼接序列；这里 1991Q4 之前缺失 |
| 10 年期利率 | 美联储 GSW 零息收益率 SVENY10 | 口径相同，数据源不同（纽约联储用 Haver） |
| TFP | 旧金山联储 Fernald 季度 TFP | 口径相同，直接取原始文件 |
| 未来 1–6 季预期政策利率 | GSW 曲线推出的远期利率（2008Q4 起） | 纽约联储用 OIS（付费数据）；这里含少量期限溢价，给了 15bp 的测量误差 |

当季代理（混频）见 `config/proxies.toml`：
- 利率和利差：模型要的是整季的日均值。已经过去的日子用实际均值，剩下的日子按最新值（利率日度上接近随机游走）。1990 年以来回测，季度过半时这样估计的误差标准差比只用季内至今的均值小约四成（季度 62% 处：联邦基金利率 8.5→5.2bp，信用利差 8.8→5.4bp，10 年期 11.2→6.4bp），最新一天的变动也能传进模型。
- GSW 收益率曲线每周才公布一次。10 年期利率和未来 1–6 季预期政策利率在 GSW 最后一天之后，按 FRED 的国债恒定期限收益率（10 年；3 个月、6 个月、1 年、2 年）的日变动延伸。
- 核心 PCE、消费和工时用已公布的月份，GDP 用亚特兰大联储 GDPNow。
- 每个代理的偏差和误差方差，都通过历史回测估计（1990 年起，排除 2020Q2–2021Q1），然后以测量误差的形式进入卡尔曼滤波。季度官方数据一公布，就替换掉代理值。
- 回测（`backtest/pit.py` 的 `backtest_proxy_config`）去掉了“其余按最新值”和延伸两项，保持登记时的做法，已发布的回测结果不受影响。

## 快照内容（给插件用）

`macro-dsge/snapshot@1`，主要字段：

- `story`：小组件显示的 DSGE 读数：`position`（相对稳态的位置）、`agents`（各主体的机制、状态、今日/本周动向）、`driver`（今日/本周主导冲击及影响）。
- `compare`：`day` 和 `week` 各自对比的是哪一天、相隔几天、是否跨季。
- `brief`：每日解读（`headline`、`detail` 一两句、`explain` 展开、`agents` 各主体的动向和原因、`sources` 引用的新闻、`source` 用的模型、`inputs` 输入条数）。
- `markets`：几只 ETF 的日涨跌、周涨跌（仅定时运行）。
- `build`：这份快照是定时运行（`live`）还是按历史数据回补（`backfill`），以及哪些序列是精确的时点数据。
- `watchlist`：只看涨跌时用的 8 行固定列表，依次是产出缺口、当季 GDP 增长、当季核心 PCE、实际利率−自然利率、一年后预期利率、信用利差、自然利率 r*、通胀锚 π*。每行有 `changes.day` 和 `changes.week`，各含 `change`（百分点）、`z`（按不确定性折算）和 `direction`（文字含义）。
- `headline`：产出缺口、实际利率减自然利率、当季核心 PCE、一年后预期政策利率、自然利率 r*。
- `agents[]`：8 个主体。每个主体有一句 `summary`，以及若干 `indicators`。每个指标包含：
  - `value`：今天对当季的估计
  - `sd`：不确定性
  - `last_quarter`：上一季度的值
  - `changes.day`、`changes.week`：今日和本周的变化（`change`、`z`、`direction`）；旧字段 `change`、`change_z`、`direction` 与 `changes.day` 相同
  - `reading`：水平解读
  - `direction`：变化含义
  - `contributions`：按冲击分组的贡献
- `steady_state`：固定的稳态值（人均增长约 1.47%、通胀 2%、名义利率约 3.85%、实际利率约 1.85%），以及 Y、C、I、K、L、w 相对稳态路径的偏离及其变化。稳态本身每天不会变。
- `drivers`：产出缺口、通胀、利率缺口、政策利率按冲击来源分解。
- `forecast`：未来 4 个季度的 GDP 增长、核心 PCE 和政策利率（模型条件均值）。
- `agents[].moves`：每个主体今日和本周变化最大的指标，写成一句话；变化小于 0.05 个标准差时写“基本持平”。
- `data`：当季代理及其覆盖程度、各序列最新日期和最新值，`series_updates.day/week` 列出今日和本周有新数据或修订的原始序列，`fetch_failures` 列出下载失败、改用缓存的文件。

另有 `output/status.json`（`macro-dsge/status@1`），记录最近一次运行是否成功。插件应以它判断数据是否过期。

## 这个模型到底有什么用

[docs/dsge_value.md](docs/dsge_value.md) 一级一级地检验（2001–2026 年，104 个季度时点，设定预先登记，代码先经独立审查）：

| 用途 | 结论 |
|---|---|
| 预测政策利率 | 有用：未来 0–4 个季度的 RMSE 比“利率不变”低约 25%，比 AR 低约 15% |
| 预测核心通胀 | 与“过去 4 季均值”和专业预测者（SPF）持平，略好于 AR |
| 预测 GDP 增长 | 没用：去掉疫情季度后，比“过去 10 年均值”差 10%–25% |
| 判断当季 | 远不如 SPF：当季 GDP 的 RMSE 是它的 1.6–1.9 倍 |
| 实时估计的变化 | 可靠：产出缺口 4 季变化与事后估计的相关 0.96（HP 滤波 0.88） |
| 实时估计的水平 | 不可靠：实时的产出缺口平均比事后估计低 2.9 个百分点，而且基本跟着人均工时走（相关 0.96） |
| 识别技术冲击 | 对上一半：不看 TFP 数据，推断值与实测 TFP 的相关约 0.5 |
| 资产择时 | 模型期限溢价在 2001 年以前显著预测国债收益，实时样本里失效；股票没有信号 |

所以小组件上最可信的是“今日、本周往哪个方向变”和预期利率路径；“相对稳态的位置”和冲击归因只能当作模型的解读。

## 美股与国债回测

问题：DSGE 读数能不能帮助预测下个月的美股和美国国债？只用每个月末当时能拿到的数据（ALFRED 实时版本）和当时估计的模型参数（每年 12 月重估一次，共 26 份），2001 年起滚动训练，2008-02 到 2026-09 做样本外检验。设定都在看结果之前写死。

- **股票**（[docs/backtest.md](docs/backtest.md)）：学习模型（梯度提升树 + 随机森林，28 个特征）做择时和行业轮动，都没有跑赢买入持有、10 个月均线或行业等权，也不比安慰剂好。但功效测试表明，这个设计连 R² 4% 的真信号都检不出来，所以它不能证明 DSGE 读数没用。复查发现并修正了 3 个小错误（休市日、一份残缺的数据版本、零利率时期的起点），结论不变。
- **国债**（[docs/bond_backtest.md](docs/bond_backtest.md)）：只用模型口径的期限溢价和产出缺口，方向按理论固定。两个信号在训练样本里始终是理论方向，但样本外不显著（Clark–West p = 0.056，安慰剂 p = 0.14），交易结果和一直持有 10 年国债差不多。对照的 Fama–Bliss 远期利差样本外 R² +2.2%。

数字、每月收益、安慰剂和 26 个参数版本都在 [results/backtest/](results/backtest/)。

## 已知局限

- **参数**：用的是 DSGE.jl 自带的 Model 1002 取值，即纽约联储较早一次估计的后验众数，还没有用最新数据重新估计。DSGE.jl 自带 SMC 估计器，重新估计要几个小时到一天。回测里已经按年重新估计了后验众数（`model/estimate_mode.jl`，`data/backtest/params/`），每日运行还没有换用。
- **工时趋势**：模型把人均工时当作平稳变量。2010 年后人口老龄化使工时比长期均值低约 5%，所以产出缺口、工时、边际成本等指标的水平明显偏负，外生需求 g 也吸收了一部分趋势差异。模型的产出缺口与人均工时的相关达 0.96，实时估计的水平平均比事后估计低 2.9 个百分点（[docs/dsge_value.md](docs/dsge_value.md#二实时估计站不站得住)）。产出缺口和通胀锚的变化比水平可靠；自然利率和实际利率缺口的变化并不比水平更稳。
- **期限溢价的趋势**：模型假定长期利率围绕预期政策利率路径波动、偏离的均值不变。2000 年以后实际的偏离持续低于此前的均值，所以按模型口径的期限溢价做国债择时在实时样本里失效。
- **数据回溯**：`macro-dsge backfill` 对 FRED 序列是精确的时点数据；GSW、SPF、Fernald 只能按公布规则近似，旧值的修订无法撤回。`update --as-of` 回到过去时仍用现在的数据版本，回看历史请用 `backfill`。
- **混频方式**：目前是季度模型加当季代理测量误差，没有改写成月度状态空间。
- **每日变化的含义**：模型是季度的，一天的利率变动只改变它对“整季均值”的估计，再经过测量误差的折扣，所以单日的结构读数变化仍然比“本周”小。FRED 的日度利率次日才公布（Baa 利差有时更晚），早上的运行看到的通常是前两个交易日的数据。

## 修改模型的流程

1. 在 `model/` 里改 Julia（换 subspec、换参数文件，或按 DSGE.jl 的方式新建模型）。
2. 运行 `julia +lts --project=model model/export_bundle.jl [subspec] [params.json]`，重新导出模型包。
3. 新状态或新冲击要在 `src/macro_dsge/agents.py` 里补上指标和冲击分组；新观测变量要在 `data/observables.py` 和 `config/series.toml` 里补上。
4. 运行 `uv run pytest -q` 和 `uv run python scripts/crosscheck_julia.py`，两者都通过才算完成。

## 环境

- Python 3.13（uv 管理，依赖见 `pyproject.toml` / `uv.lock`）
- Julia 1.10 LTS（juliaup 的 `lts` 通道）。DSGE.jl 的依赖在 Julia 1.13 上解析不出来，而且 `ModelConstructors`、`StateSpaceRoutines`、`SMC`、`DSGE` 都需要从纽约联储 GitHub 主分支安装：已注册的旧版本把 DataFrames 锁在 0.22，无法在新版 Julia 上安装。精确版本记录在 `model/Manifest.toml`。
- 下载的数据在 `data/`，生成的快照在 `output/`，都不进 Git。

## 许可与数据来源

代码以 [MIT 许可](LICENSE) 开源。模型来自纽约联储的 [DSGE.jl](https://github.com/FRBNY-DSGE/DSGE.jl)（BSD-3 许可），`bundle/` 里的模型包由它导出。本仓库不转发原始数据：FRED/ALFRED、费城联储 SPF、美联储 GSW 收益率曲线、Kenneth French 数据库等都在运行时从各自的公开地址下载，使用时请遵守各来源的条款。这里的回测和解读都不是投资建议。
