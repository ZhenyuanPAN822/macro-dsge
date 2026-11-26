"""LLM analysis: input shape, citation checks, provider settings, fallbacks; RSS parsing."""

import json

import pytest

from macro_dsge import brief
from macro_dsge.context import parse_rss

SNAP = {
    "as_of": "2026-11-25", "quarter": {"current": "2026Q4", "progress": 0.6},
    "compare": {"day": {"as_of": "2026-11-24", "days": 1, "quarter_changed": False},
                "week": {"as_of": "2026-11-18", "days": 7, "quarter_changed": False}},
    "watchlist": [{"id": "agg_core_pce", "name": "当季核心 PCE", "full_name": "当季核心 PCE 通胀（模型）",
                   "unit": "%（年化）", "value": 2.9,
                   "changes": {"day": {"change": 0.79, "z": 2.1, "direction": "当季通胀估计上调"},
                               "week": {"change": 0.79, "z": 2.1, "direction": "当季通胀估计上调"}}}],
    "drivers": {"agg_core_pce": [{"group": "markup", "name": "价格加成冲击", "value": 0.4, "change": 0.7,
                                  "change_week": 0.7}]},
    "agents": [{"name": "厂商", "moves": {"day": "价格加成冲击 +0.10", "week": "价格加成冲击 +0.10"}}],
    "data": {"series_updates": {"day": [{"series": "PCEPILFE", "last_observation": "2026-10-01",
                                         "previous_observation": "2026-09-01", "last_value": 131.3,
                                         "previous_value": 130.9}], "week": []}},
}
CTX = {
    "news": [{"id": "n1", "source": "CNBC", "feed": "CNBC Economy", "title": "Inflation gauge accelerated",
              "summary": "", "url": "https://example.com/a", "published": "2026-11-25T13:30+00:00"}],
    "releases": [{"date": "2026-11-25", "release": "Personal Income and Outlays"}],
    "markets": [{"symbol": "TLT", "name": "长期美债 ETF", "meaning": "", "date": "2026-11-25",
                 "close": 82.2, "day_pct": 0.91, "week_pct": 2.5, "week_from": "2026-11-18"}],
    "errors": [],
}


def test_analysis_input_is_structured():
    payload = brief.analysis_input(SNAP, {"PCEPILFE": "核心 PCE 价格指数"}, CTX)
    assert payload["model"]["指标"][0]["今日"]["变化"] == 0.79
    assert payload["model"]["冲击分解"]["当季核心 PCE 通胀（模型）"][0]["来源"] == "价格加成冲击"
    assert payload["data"]["今日新数据"][0]["新"]["值"] == 131.3
    assert payload["news"][0]["id"] == "n1" and payload["news"][0]["时间"] == "11-25 08:30"  # New York time
    json.dumps(payload, ensure_ascii=False)


def test_validate_keeps_only_known_citations():
    out = {"headline": "成本推动让厂商提价意愿增强", "short": "10 月核心 PCE 走高。", "explain": "…",
           "agents": [{"agent": "厂商", "move": "提价意愿增强", "why": "按菲利普斯曲线，加成上升推高通胀",
                       "cites": ["n1", "n9", "data:PCEPILFE", "data:GDP", "release:Personal Income and Outlays"]}],
           "cites": ["n1", "n2"]}
    got = brief._validate(out, CTX, SNAP)
    assert got["agents"][0]["move"] == "提价意愿增强"
    assert got["agents"][0]["cites"] == ["n1", "data:PCEPILFE", "release:Personal Income and Outlays"]
    assert [s["id"] for s in got["sources"]] == ["n1"] and got["sources"][0]["url"] == "https://example.com/a"
    assert got["detail"] == "10 月核心 PCE 走高。"


@pytest.fixture(autouse=True)
def _no_local_llm_settings(monkeypatch, tmp_path):
    """Tests must not pick up this machine's config/local.toml or LLM_* variables."""
    monkeypatch.setattr(brief, "LOCAL_CONFIG", tmp_path / "local.toml")
    for v in ("LLM_BASE_URL", "LLM_MODEL", "LLM_TIMEOUT"):
        monkeypatch.delenv(v, raising=False)


def test_second_model_used_when_first_fails(monkeypatch):
    monkeypatch.setattr(brief, "api_key", lambda name: "sk-secret")
    calls = []

    def fake_call(model, timeout, payload, key, url=None):
        calls.append(model)
        if model == brief.MODELS[0][0]:
            raise TimeoutError("slow")
        return {"headline": "标题", "short": "一句话。", "explain": "", "agents": [], "cites": []}

    monkeypatch.setattr(brief, "_call", fake_call)
    got = brief.deepseek_brief(SNAP, {}, CTX)
    assert calls == [m for m, _ in brief.MODELS]
    assert got["source"] == f"deepseek:{brief.MODELS[1][0]}" and "slow" in got["error"]
    assert got["inputs"]["news"] == 1


def test_parse_rss_cleans_items():
    body = b"""<?xml version="1.0"?><rss><channel>
      <item><title>Fed holds rates &amp;amp; signals hike - Reuters</title><link>https://n.example/1</link>
        <pubDate>Wed, 25 Nov 2026 14:00:00 GMT</pubDate><source url="https://reuters.com">Reuters</source>
        <description>&lt;a href="x"&gt;Fed holds rates &amp;amp; signals hike&lt;/a&gt;</description></item>
      <item><title>No date</title></item>
    </channel></rss>"""
    items = parse_rss(body, "Google News: Fed")
    assert len(items) == 1
    it = items[0]
    assert it["title"] == "Fed holds rates & signals hike - Reuters" and it["source"] == "Reuters"
    assert it["summary"] == "" and it["published"] == "2026-11-25T14:00:00+00:00"


def test_default_llm_is_deepseek(monkeypatch):
    monkeypatch.setattr(brief, "api_key", lambda name: "sk-ds" if name == "deepseek" else None)
    cfg = brief.llm_settings()
    assert cfg["url"] == "https://api.deepseek.com/chat/completions"
    assert cfg["models"] == brief.MODELS and cfg["key"] == "sk-ds" and cfg["label"] == "deepseek"


def test_any_openai_compatible_llm(monkeypatch, tmp_path):
    monkeypatch.setattr(brief, "api_key", lambda name: "sk-own" if name == "llm" else "sk-ds")
    brief.LOCAL_CONFIG.write_text('[llm]\nbase_url = "https://llm.example/v1/"\nmodel = "m-1"\ntimeout = 60\n')
    cfg = brief.llm_settings()
    assert cfg == {"url": "https://llm.example/v1/chat/completions", "models": [("m-1", 60)],
                   "key": "sk-own", "label": "llm"}
    monkeypatch.setenv("LLM_MODEL", "m-2")              # environment overrides the file
    assert brief.llm_settings()["models"] == [("m-2", 60)]
    seen = {}

    def fake_call(model, timeout, payload, key, url=None):
        seen.update(model=model, key=key, url=url)
        return {"headline": "标题", "short": "一句话。", "explain": "", "agents": [], "cites": []}

    monkeypatch.setattr(brief, "_call", fake_call)
    got = brief.llm_brief(SNAP, {}, CTX)
    assert got["source"] == "llm:m-2" and seen == {"model": "m-2", "key": "sk-own",
                                                   "url": "https://llm.example/v1/chat/completions"}


def test_llm_base_url_without_model_falls_back_to_rules(monkeypatch):
    monkeypatch.setattr(brief, "api_key", lambda name: "sk-secret")
    monkeypatch.setenv("LLM_BASE_URL", "https://llm.example/v1")
    got = brief.llm_brief(SNAP, {}, CTX)
    assert got["source"] == "rules" and "LLM_MODEL" in got["error"] and "sk-secret" not in got["error"]
