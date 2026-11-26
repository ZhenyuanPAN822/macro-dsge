"""The DSGE reading the widget shows: not the data, but what the model makes of it.

Three parts, all computed from the snapshot itself (no LLM):

- position: where the economy sits relative to its steady state (output
  gap, and Y, C, I, K, L, w off their steady-state paths);
- agents: what each decision maker is doing, read through the equation that
  governs it (household Euler equation, firm Phillips curve, BGG financial
  accelerator, Taylor rule, ...), with today's and this week's move;
- driver: which structural shock moved the economy today and this week,
  from the shock decomposition.

Schema (``snapshot["story"]``):

    position{ reading, output_gap, steady[ {name, value, day, week} ] }
    agents[ {id, name, mechanism, state, metric{name, value, unit},
             day{arrow, text, change, z} | null, week{...} | null} ]
    driver{ day{group, name, effects[ {name, change} ]} | null, week{...} | null }

``arrow`` is -2, -1, 0, 1 or 2: direction of the agent's key quantity, 2 when
the move is at least half a standard deviation.
"""

from __future__ import annotations

from dataclasses import dataclass

FLAT_Z = 0.1      # smaller moves read as "基本不变"
STRONG_Z = 0.5    # at least this many standard deviations gets a bold arrow


@dataclass(frozen=True)
class AgentView:
    agent: str
    name: str            # short name for the widget
    mechanism: str       # the model block behind the agent, in words
    key: str             # indicator whose change is the agent's move
    up: str              # what a rise of ``key`` means, at most 6 characters
    down: str
    state: tuple[str, ...]  # indicators whose readings describe where the agent is


AGENT_VIEWS = [
    AgentView("household", "家庭", "欧拉方程：实际利率高于自然利率时多储蓄、少消费",
              "hh_real_rate_gap", "更想储蓄", "更愿消费", ("hh_real_rate_gap",)),
    AgentView("firm", "厂商", "菲利普斯曲线：成本与加成决定提价",
              "firm_price_markup", "提价意愿增强", "提价意愿减弱", ("firm_price_markup",)),
    AgentView("finance", "金融", "金融加速器：企业净值越低，借钱越贵",
              "fin_spread", "融资变贵", "融资改善", ("fin_net_worth", "fin_leverage")),
    AgentView("central_bank", "央行", "泰勒规则：按通胀和产出缺口定利率，偏离部分即政策松紧",
              "cb_policy_shock", "相对规则收紧", "相对规则放松", ("cb_policy_shock", "cb_forward_guidance")),
    AgentView("government", "外需", "外生需求：政府支出、净出口等模型之外的需求",
              "gov_spending", "需求走强", "需求走弱", ("gov_spending",)),
    AgentView("supply", "供给", "技术：全要素生产率的增长",
              "sup_tfp_growth", "生产率加快", "生产率放慢", ("sup_tfp_growth",)),
    AgentView("anchors", "长期锚", "长期通胀目标 π* 与长期自然利率 r*",
              "anc_natural_rate_10y", "长期利率上移", "长期利率下移", ()),
]

SHORT_GROUPS = {
    "demand_household": "家庭需求", "investment": "投资效率", "government": "外生需求",
    "technology": "技术", "price_markup": "成本推动", "wage_markup": "工资推动",
    "monetary": "货币政策", "financial": "金融风险", "inflation_target": "通胀锚",
    "measurement": "数据噪音", "initial": "初始条件",
}
DRIVER_EFFECTS = [("agg_core_pce", "通胀"), ("agg_output_gap", "产出缺口"),
                  ("hh_real_rate_gap", "利率缺口"), ("cb_policy_rate", "政策利率")]


def _move(view: AgentView, changes: dict | None) -> dict | None:
    if changes is None:
        return None
    z = changes.get("z")
    size = abs(z) if z is not None else (1.0 if abs(changes["change"]) >= 0.005 else 0.0)
    sign = 1 if changes["change"] > 0 else -1
    if size < FLAT_Z:
        return {"arrow": 0, "text": "基本不变", "change": changes["change"], "z": z}
    return {"arrow": sign * (2 if size >= STRONG_Z else 1), "text": view.up if sign > 0 else view.down,
            "change": changes["change"], "z": z}


def _state(view: AgentView, rows: dict[str, dict]) -> str:
    if view.agent == "anchors":
        pi, r = rows["anc_inflation_target"]["value"], rows["anc_natural_rate"]["value"]
        return f"通胀目标 {pi:.2f}%，自然利率 {r:.2f}%"
    readings = [rows[i]["reading"] for i in view.state if rows[i]["reading"] and rows[i]["reading"] != "接近常态"]
    return "，".join(dict.fromkeys(readings)) or "接近常态"


def _unit(unit: str) -> str:
    return "pp" if unit.startswith("百分点") else ("%" if unit.startswith("%") else "")


def _driver(snap: dict, key: str) -> dict | None:
    change_key = "change" if key == "day" else "change_week"
    if snap["compare"].get(key) is None:
        return None
    totals: dict[str, float] = {}
    names: dict[str, str] = {}
    for iid, _ in DRIVER_EFFECTS[:2]:  # judge the driver by inflation and the output gap
        for r in snap["drivers"].get(iid, []):
            if r.get(change_key) is not None:
                totals[r["group"]] = totals.get(r["group"], 0.0) + abs(r[change_key])
                names[r["group"]] = r["name"]
    if not totals:
        return None
    group = max(totals, key=totals.get)
    if totals[group] < 0.02:
        return None
    effects = []
    for iid, label in DRIVER_EFFECTS:
        row = next((r for r in snap["drivers"].get(iid, []) if r["group"] == group), None)
        if row and row.get(change_key) is not None and abs(row[change_key]) >= 0.01:
            effects.append({"name": label, "change": round(row[change_key], 2)})
    return {"group": group, "name": SHORT_GROUPS.get(group, names[group]), "full_name": names[group],
            "effects": effects}


def build_story(snap: dict) -> dict:
    rows = {i["id"]: i for ag in snap["agents"] for i in ag["indicators"]}
    agents = []
    for v in AGENT_VIEWS:
        key = rows[v.key]
        agents.append({
            "id": v.agent, "name": v.name, "mechanism": v.mechanism, "state": _state(v, rows),
            "metric": {"name": key["name"], "value": key["value"], "unit": _unit(key["unit"])},
            "day": _move(v, key["changes"]["day"]), "week": _move(v, key["changes"]["week"]),
        })
    gap = rows["agg_output_gap"]
    steady = [{"name": d["name"], "value": d["value"], "day": d["change"], "week": d["change_week"]}
              for d in snap["steady_state"]["deviations"]]
    return {
        "position": {"reading": gap["reading"] or "接近稳态", "output_gap": gap["value"], "steady": steady},
        "agents": agents,
        "driver": {"day": _driver(snap, "day"), "week": _driver(snap, "week")},
    }
