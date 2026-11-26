"""The day's analysis: why the model's readings moved, in plain Chinese.

DeepSeek receives a structured input, not free text:

- the model: every watchlist row with today's and this week's change, its
  size in standard deviations, and the shock decomposition of the main
  indicators (which kind of shock moved them);
- the data: model inputs that got a new value since the comparison day
  (old → new), and FRED's calendar of official releases;
- markets: daily and weekly % moves of a few ETFs;
- news: recent macro headlines, each with an id it must cite.

The model's structural reading (``story``: position relative to steady state,
what each agent is doing, the dominant shock) is the backbone; the analysis
explains it through each agent's mechanism. It returns a headline, one or two
sentences for the widget, a longer explanation for the app, and up to four
agent moves with citations. Citations
are checked against the input; unknown ids are dropped. Without a key, or
when both models fail, a rule-based sentence stands in. Backfilled snapshots
always use the rule-based one.
"""

from __future__ import annotations

import json
import os
import tomllib
import urllib.request
from datetime import datetime
from zoneinfo import ZoneInfo

from macro_dsge.paths import CONFIG_DIR
from macro_dsge.secrets import api_key, scrub

# Any OpenAI-compatible chat API works. Defaults: DeepSeek.
#   key       LLM_API_KEY or Keychain macro-dsge.llm-api-key (else the DeepSeek key)
#   base_url  LLM_BASE_URL or config/local.toml [llm] base_url
#   model     LLM_MODEL or config/local.toml [llm] model (and optional timeout, seconds)
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
MODELS = [("deepseek-v4-pro", 240), ("deepseek-flash", 120)]  # DeepSeek defaults: (model, timeout s), tried in order
LOCAL_CONFIG = CONFIG_DIR / "local.toml"   # per-machine settings, not in Git
NEW_YORK = ZoneInfo("America/New_York")
LIMITS = {"headline": 30, "short": 90, "explain": 600}

SYSTEM = """你是给普通读者写宏观日报的分析师，用纽约联储 DSGE 模型（Model 1002）的视角解释经济。用户给你一份结构化 JSON：
- story：模型的结构性读数，是解读的主体。
  · position：经济相对稳态（长期均衡路径）的位置，产出缺口和 Y、C、I、K、L、w 的偏离（%）。
  · agents：各主体在做什么。每个主体有它遵循的机制（家庭的欧拉方程、厂商的菲利普斯曲线、金融加速器、央行的泰勒规则等）、当前状态，以及今日、本周的动向（arrow 为方向，±2 表示超过半个标准差的明显变化）。
  · driver：冲击分解得出的今日、本周主导冲击，以及它对通胀、产出缺口、利率的影响（百分点）。
- model：各指标今日、本周的数值变化和标准差倍数，以及更细的冲击分解。
- data：模型输入里有新值的数据（旧值→新值），以及“已公布的官方数据”（FRED 发布日历，全部已经公布）。
- markets：几只 ETF 的日涨跌、周涨跌（%），只作旁证。
- news：最近约 36 小时的新闻，每条有 id（如 n3）。

任务：用 DSGE 的逻辑讲清楚“今天经济里各主体发生了什么、为什么”：新数据或新闻 → 模型把它理解成哪种冲击 → 各主体的行为怎么变（按各自的机制）→ 经济相对稳态的位置怎么变。再简单交代本周。

规则：
1. 以 story 为主线：先讲主导冲击，再讲动向明显（arrow 为 ±2 或 ±1）的主体，用它们的机制解释行为（例如“通胀预期上升使实际利率相对自然利率下降，按欧拉方程家庭更愿消费”）。不要把数据罗列当成解读。
2. 冲击的来源优先用 data 里新公布的数据，其次用 news；找不到时直接说“新闻里没有直接原因”。
3. 只能用输入里的信息，不能补充外部事件或数字。不给投资建议。
4. 引用：新闻写 id；数据写 "data:序列代码"；发布日历写 "release:发布名称"。正文里不要出现引用代码。
5. 模型的读数和市场涨跌是两回事，市场只作旁证。
6. 模型对当季的数值叫“估计”，不要叫“预期”；“预期”只用于对未来的看法。发布日历里的数据都已公布，不要说成即将公布；没有明确的未来事件就不写“接下来留意”。
7. 绝对值小于 0.05 个百分点的变化算基本不变。今日和本周几乎相同时，说明本周的变化都发生在今天，只说一次。
8. 简体中文，面向非专业读者；机制和术语第一次出现时用括号简单解释。

只输出 JSON：
{"headline": "不超过 24 个汉字，今天经济里最重要的一件事（用主体或冲击来说）",
 "short": "一到两句、不超过 70 个汉字：什么冲击、哪个主体怎么变",
 "explain": "四到七句、不超过 350 个汉字：主导冲击及其来源、各主体按机制的反应、相对稳态的位置、本周累计、市场旁证",
 "agents": [{"agent": "主体名（家庭/厂商/金融/央行/外需/供给/长期锚）", "move": "不超过 8 个汉字的动向", "why": "不超过 40 个汉字，按机制说明原因", "cites": ["n3", "data:PCEPILFE"]}],
 "cites": ["本次用到的全部引用"]}
agents 最多 4 条，只写今天有动向的主体，按重要性排序。"""


def rule_brief(snap: dict) -> dict:
    """The largest weekly move (or daily, before a week exists), in words."""
    key = "week" if snap["compare"].get("week") else "day"
    rows = [w for w in snap["watchlist"] if w["changes"].get(key) and w["changes"][key]["z"] is not None]
    if not rows:
        return {"headline": "还没有可比较的历史快照", "detail": "", "source": "rules"}
    top = max(rows, key=lambda w: abs(w["changes"][key]["z"]))
    c = top["changes"][key]
    label = "本周" if key == "week" else "今日"
    if abs(c["change"]) < 0.005 or not c["direction"]:
        return {"headline": f"{label}各项基本持平", "detail": "", "source": "rules"}
    return {"headline": f"{label}{top['name']}{c['change']:+.2f}，{c['direction']}",
            "detail": "", "source": "rules"}


def _local(iso: str) -> str:
    try:
        return datetime.fromisoformat(iso).astimezone(NEW_YORK).strftime("%m-%d %H:%M")
    except ValueError:
        return iso


def analysis_input(snap: dict, descs: dict[str, str], ctx: dict) -> dict:
    def ch(c):
        return None if c is None else {"变化": c["change"], "标准差倍数": c["z"], "含义": c["direction"]}

    names = {w["id"]: w["full_name"] for w in snap["watchlist"]}
    shocks = {}
    for iid, rows in snap.get("drivers", {}).items():
        moved = sorted((r for r in rows if r.get("change") is not None), key=lambda r: -abs(r["change"]))[:3]
        shocks[names.get(iid, iid)] = [{"来源": r["name"], "今日变化": r["change"], "本周变化": r.get("change_week")}
                                       for r in moved]

    def updates(key):
        return [{"序列": u["series"], "说明": descs.get(u["series"], ""),
                 "旧": {"日期": u["previous_observation"], "值": u.get("previous_value")},
                 "新": {"日期": u["last_observation"], "值": u.get("last_value")}}
                for u in snap["data"].get("series_updates", {}).get(key, [])]

    return {
        "story": snap.get("story"),
        "model": {
            "日期": snap["as_of"], "当季": snap["quarter"]["current"],
            "季度进度": snap["quarter"].get("progress"),
            "今日对比": snap["compare"].get("day"), "本周对比": snap["compare"].get("week"),
            "指标": [{"名称": w["full_name"], "简称": w["name"], "现值": w["value"], "单位": w["unit"],
                    "今日": ch(w["changes"].get("day")), "本周": ch(w["changes"].get("week"))}
                   for w in snap["watchlist"]],
            "冲击分解": shocks,
            "各主体": {a["name"]: a.get("moves") for a in snap.get("agents", [])},
        },
        "data": {"今日新数据": updates("day"), "本周新数据": updates("week"),
                 "已公布的官方数据": ctx.get("releases", [])},
        "markets": [{k: m[k] for k in ("name", "meaning", "date", "day_pct", "week_pct")}
                    for m in ctx.get("markets", [])],
        "news": [{"id": n["id"], "时间": _local(n["published"]), "来源": n["source"], "标题": n["title"],
                  **({"摘要": n["summary"]} if n.get("summary") else {})} for n in ctx.get("news", [])],
    }


def llm_settings() -> dict:
    """Where the analysis goes: url, models [(model, timeout)], key, label. Never logs the key."""
    local = {}
    if LOCAL_CONFIG.exists():
        local = tomllib.loads(LOCAL_CONFIG.read_text()).get("llm", {})
    base = (os.environ.get("LLM_BASE_URL") or local.get("base_url") or "").strip().rstrip("/")
    model = (os.environ.get("LLM_MODEL") or local.get("model") or "").strip()
    timeout = int(os.environ.get("LLM_TIMEOUT") or local.get("timeout") or 240)
    key = api_key("llm") or api_key("deepseek")
    if base and not model:
        raise ValueError("LLM_BASE_URL is set but LLM_MODEL is not")
    base = base or DEEPSEEK_BASE_URL
    models = [(model, timeout)] if model else MODELS
    url = base if base.endswith("/chat/completions") else f"{base}/chat/completions"
    label = "deepseek" if "api.deepseek.com" in base else "llm"
    return {"url": url, "models": models, "key": key, "label": label}


def _call(model: str, timeout: int, payload: dict, key: str, url: str = f"{DEEPSEEK_BASE_URL}/chat/completions") -> dict:
    body = {"model": model, "temperature": 0.3, "max_tokens": 8000,  # it reasons before answering
            "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]}
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        reply = json.load(resp)
    return json.loads(reply["choices"][0]["message"]["content"])


def _validate(out: dict, ctx: dict, snap: dict) -> dict:
    news = {n["id"]: n for n in ctx.get("news", [])}
    series = {u["series"] for k in ("day", "week") for u in snap["data"].get("series_updates", {}).get(k, [])}
    releases = {r["release"] for r in ctx.get("releases", [])}

    def ok(c):
        c = str(c).strip()
        if c in news:
            return True
        if c.startswith("data:"):
            return c[5:] in series
        return c.startswith("release:") and c[8:] in releases

    def text(k):
        return str(out.get(k, "")).strip()[:LIMITS[k]]

    agents = []
    for a in (out.get("agents") or [])[:4]:
        if isinstance(a, dict) and a.get("agent"):
            agents.append({"agent": str(a["agent"])[:6], "move": str(a.get("move", ""))[:12],
                           "why": str(a.get("why", ""))[:80],
                           "cites": [str(c) for c in (a.get("cites") or []) if ok(c)]})
    cited = [str(c) for c in (out.get("cites") or []) if ok(c)]
    cited += [c for a in agents for c in a["cites"] if c not in cited]
    sources = [{"id": c, "title": news[c]["title"], "source": news[c]["source"], "url": news[c]["url"],
                "published": news[c]["published"]} for c in cited if c in news]
    if not text("headline") or not text("short"):
        raise ValueError("missing headline or short")
    return {"headline": text("headline"), "detail": text("short"), "explain": text("explain"),
            "agents": agents, "cites": cited, "sources": sources}


def llm_brief(snap: dict, descs: dict[str, str], ctx: dict | None = None) -> dict:
    """Ask the LLM for the analysis; fall back to the rule-based sentence on any failure."""
    ctx = ctx or {}
    fallback = rule_brief(snap)
    try:
        cfg = llm_settings()
    except (ValueError, OSError, tomllib.TOMLDecodeError) as err:
        return {**fallback, "error": f"LLM settings: {err}"[:200]}
    key = cfg["key"]
    if key is None:
        return fallback
    payload = analysis_input(snap, descs, ctx)
    inputs = {"news": len(ctx.get("news", [])), "releases": len(ctx.get("releases", [])),
              "markets": len(ctx.get("markets", [])), "context_errors": ctx.get("errors", [])}
    errors = []
    for model, timeout in cfg["models"]:
        try:
            out = _validate(_call(model, timeout, payload, key, url=cfg["url"]), ctx, snap)
        except Exception as err:
            errors.append(scrub(f"{model}: {type(err).__name__}: {err}", key)[:200])
            continue
        return {**out, "source": f"{cfg['label']}:{model}", "generated_at": datetime.now().isoformat(timespec="seconds"),
                "inputs": inputs, **({"error": "; ".join(errors)} if errors else {})}
    return {**fallback, "inputs": inputs, "error": "; ".join(errors)}


deepseek_brief = llm_brief   # earlier name
