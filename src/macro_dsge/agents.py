"""What each economic agent is doing, read off the smoothed model state.

Every indicator is a linear function of the state vector s_t, so its value,
its standard deviation (from the smoothed covariance) and its decomposition by
shock all come from one weight vector. Indicators are defined below in terms
of state names, pseudo-observables and observables of the bundle; changing the
model (e.g. adding a labor-market block) means adding entries here.

Units: model states are percent deviations from the steady-state path; rates
are quarterly, so ``annualize=True`` multiplies by 4.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from macro_dsge.bundle import Bundle

Term = tuple[str, str, float]  # (kind: state|pseudo|obs, name, coefficient)


@dataclass(frozen=True)
class Indicator:
    id: str
    agent: str
    name: str
    unit: str
    terms: tuple[Term, ...]
    annualize: bool = False
    include_constant: bool = True
    horizon: int = 0                      # quarters ahead (model expectation)
    up: str = ""                          # what a rise means, in words
    down: str = ""                        # what a fall means
    threshold: float = 0.0                # |value| below this reads as "neutral"
    positive: str = ""                    # reading when value > threshold
    negative: str = ""                    # reading when value < -threshold
    neutral: str = "接近常态"
    decimals: int = 2


@dataclass(frozen=True)
class Agent:
    id: str
    name: str
    blurb: str


AGENTS: list[Agent] = [
    Agent("household", "家庭", "消费与储蓄（欧拉方程）、劳动供给"),
    Agent("firm", "厂商", "定价（菲利普斯曲线）、投资与资本使用"),
    Agent("finance", "企业融资与金融", "企业家净值、杠杆与信用利差（BGG 金融加速器）"),
    Agent("central_bank", "央行", "政策利率、偏离规则的部分与前瞻指引"),
    Agent("government", "政府与外部需求", "政府支出和净出口等外生需求"),
    Agent("supply", "技术与供给", "全要素生产率与长期增长"),
    Agent("anchors", "长期锚", "随时间缓慢移动的通胀目标与长期自然利率"),
    Agent("aggregate", "宏观总览", "产出缺口、增长与通胀"),
]


def _ind(**kw) -> Indicator:
    kw["terms"] = tuple(kw["terms"])
    return Indicator(**kw)


INDICATORS: list[Indicator] = [
    # ---------------- household
    _ind(id="hh_real_rate_gap", agent="household", name="实际利率 − 自然利率", unit="百分点（年化）",
         terms=[("pseudo", "ExAnteRealRate", 1.0), ("pseudo", "NaturalRate", -1.0)], annualize=True,
         up="储蓄更划算，家庭倾向少花钱", down="储蓄回报相对下降，家庭倾向多花钱",
         threshold=0.25, positive="利率偏紧，压抑消费", negative="利率偏松，支撑消费"),
    _ind(id="hh_consumption_gap", agent="household", name="消费缺口（相对弹性价格经济）", unit="%",
         terms=[("state", "c_t", 1.0), ("state", "c_f_t", -1.0)],
         up="消费相对潜在水平走强", down="消费相对潜在水平走弱",
         threshold=0.5, positive="消费高于潜在水平", negative="消费低于潜在水平"),
    _ind(id="hh_demand_shock", agent="household", name="消费意愿冲击 b", unit="%",
         terms=[("state", "b_t", 1.0)],
         up="家庭更愿意花钱、少持有安全资产", down="家庭更想持有安全资产（风险溢价上升）",
         threshold=0.1, positive="消费意愿偏强", negative="偏好安全资产"),
    _ind(id="hh_expected_consumption_growth", agent="household", name="预期下季消费增长（相对趋势）", unit="%",
         terms=[("state", "Ec_t", 1.0), ("state", "c_t", -1.0)],
         up="家庭预期未来消费更高", down="家庭预期未来消费走低",
         threshold=0.05, positive="预期消费回升", negative="预期消费放缓"),
    _ind(id="hh_hours", agent="household", name="工时（相对稳态）", unit="%",
         terms=[("state", "L_t", 1.0)], up="劳动投入增加", down="劳动投入减少",
         threshold=1.0, positive="工时偏多", negative="工时偏少"),
    _ind(id="hh_wage_markup", agent="household", name="工资加成冲击", unit="%",
         terms=[("state", "λ_w_t", 1.0)], up="工资议价能力或劳动供给意愿收紧", down="劳动供给更宽松",
         threshold=0.1, positive="劳动供给偏紧", negative="劳动供给偏松"),
    # ---------------- firms
    _ind(id="firm_marginal_cost", agent="firm", name="实际边际成本", unit="%",
         terms=[("pseudo", "MarginalCost", 1.0)], include_constant=False,
         up="成本压力上升，推高通胀", down="成本压力下降",
         threshold=1.0, positive="成本压力偏高", negative="成本压力偏低"),
    _ind(id="firm_price_markup", agent="firm", name="价格加成冲击", unit="%",
         terms=[("state", "λ_f_t", 1.0)], up="提价意愿增强（成本推动）", down="提价意愿减弱",
         threshold=0.05, positive="提价压力", negative="降价压力"),
    _ind(id="firm_inflation", agent="firm", name="当季通胀（模型）", unit="%（年化）",
         terms=[("pseudo", "π_t", 1.0)], annualize=True,
         up="当季通胀估计上调", down="当季通胀估计下调"),
    _ind(id="firm_expected_inflation", agent="firm", name="预期下季通胀", unit="%（年化）",
         terms=[("pseudo", "π_t", 1.0)], annualize=True, horizon=1,
         up="预期通胀上升", down="预期通胀下降"),
    _ind(id="firm_tobin_q", agent="firm", name="资本价值（托宾 q）", unit="%",
         terms=[("state", "qk_t", 1.0)], up="资本更值钱，投资更有吸引力", down="资本估值下降，投资动力减弱",
         threshold=1.0, positive="资本估值偏高", negative="资本估值偏低"),
    _ind(id="firm_investment", agent="firm", name="投资（相对稳态）", unit="%",
         terms=[("state", "i_t", 1.0)], up="投资走强", down="投资走弱",
         threshold=1.0, positive="投资偏强", negative="投资偏弱"),
    _ind(id="firm_utilization", agent="firm", name="资本利用率", unit="%",
         terms=[("state", "u_t", 1.0)], up="设备开得更足", down="设备闲置增加",
         threshold=1.0, positive="产能利用偏高", negative="产能利用偏低"),
    _ind(id="firm_investment_efficiency", agent="firm", name="投资效率冲击 μ", unit="%",
         terms=[("state", "μ_t", 1.0)], up="把投资变成资本更容易", down="投资转化效率下降",
         threshold=0.5, positive="投资效率偏高", negative="投资效率偏低"),
    # ---------------- finance
    _ind(id="fin_spread", agent="finance", name="信用利差（模型拟合）", unit="百分点（年化）",
         terms=[("obs", "obs_spread", 1.0)], annualize=True,
         up="企业外部融资变贵", down="企业融资条件改善"),
    _ind(id="fin_net_worth", agent="finance", name="企业家净值", unit="%",
         terms=[("state", "n_t", 1.0)], up="企业资产负债表改善", down="企业资产负债表恶化",
         threshold=2.0, positive="净值偏高", negative="净值偏低"),
    _ind(id="fin_leverage", agent="finance", name="杠杆（资本价值 − 净值）", unit="%",
         terms=[("state", "qk_t", 1.0), ("state", "kbar_t", 1.0), ("state", "n_t", -1.0)],
         up="杠杆上升", down="杠杆下降", threshold=2.0, positive="杠杆偏高", negative="杠杆偏低"),
    _ind(id="fin_risk_shock", agent="finance", name="风险冲击 σω", unit="%",
         terms=[("state", "σ_ω_t", 1.0)], up="企业经营风险上升，贷款人要求更高溢价",
         down="风险感知下降", threshold=0.1, positive="风险偏高", negative="风险偏低"),
    # ---------------- central bank
    _ind(id="cb_policy_rate", agent="central_bank", name="政策利率（模型当季）", unit="%（年化）",
         terms=[("pseudo", "NominalFFR", 1.0)], annualize=True,
         up="当季政策利率估计上调", down="当季政策利率估计下调"),
    _ind(id="cb_rate_gap", agent="central_bank", name="名义利率 − 名义自然利率", unit="百分点（年化）",
         terms=[("pseudo", "NominalRateGap", 1.0)], annualize=True,
         up="货币政策相对更紧", down="货币政策相对更松",
         threshold=0.25, positive="政策偏紧", negative="政策偏松"),
    _ind(id="cb_policy_shock", agent="central_bank", name="偏离泰勒规则的部分", unit="百分点（年化）",
         terms=[("state", "rm_t", 1.0)], annualize=True,
         up="利率比规则更高", down="利率比规则更低",
         threshold=0.1, positive="比规则更紧", negative="比规则更松"),
    _ind(id="cb_expected_rate_4q", agent="central_bank", name="一年后预期政策利率", unit="%（年化）",
         terms=[("pseudo", "NominalFFR", 1.0)], annualize=True, horizon=4,
         up="市场与模型预期加息/少降息", down="预期降息/少加息"),
    _ind(id="cb_forward_guidance", agent="central_bank", name="前瞻指引（已预告的未来偏离之和）", unit="百分点（年化）",
         terms=[("state", f"rm_tl{i}", 1.0) for i in range(1, 7)], annualize=True,
         up="未来政策路径被预告得更紧", down="未来政策路径被预告得更松",
         threshold=0.1, positive="预告偏紧", negative="预告偏松"),
    # ---------------- government
    _ind(id="gov_spending", agent="government", name="外生需求（政府支出与净出口等）", unit="%",
         terms=[("state", "g_t", 1.0)], up="外生需求走强", down="外生需求走弱",
         threshold=2.0, positive="外生需求偏强", negative="外生需求偏弱"),
    # ---------------- supply
    _ind(id="sup_tfp_growth", agent="supply", name="技术增长（相对趋势）", unit="%（年化）",
         terms=[("pseudo", "z_t", 1.0)], annualize=True, include_constant=False,
         up="生产率增长加快", down="生产率增长放慢",
         threshold=0.5, positive="生产率增长高于趋势", negative="生产率增长低于趋势"),
    _ind(id="sup_persistent_growth", agent="supply", name="持续性增长成分 zp", unit="%（年化）",
         terms=[("state", "zp_t", 1.0)], annualize=True,
         up="长期增长前景上修", down="长期增长前景下修",
         threshold=0.1, positive="长期增长偏强", negative="长期增长偏弱"),
    _ind(id="sup_labor_productivity", agent="supply", name="劳动生产率增长", unit="%（年化）",
         terms=[("pseudo", "LaborProductivityGrowth", 1.0)], annualize=True,
         up="劳动生产率增长加快", down="劳动生产率增长放慢"),
    # ---------------- anchors (the moving part of the "steady state")
    _ind(id="anc_inflation_target", agent="anchors", name="长期通胀锚 π*", unit="%（年化）",
         terms=[("pseudo", "LongRunInflation", 1.0)], annualize=True,
         up="长期通胀预期上移", down="长期通胀预期下移"),
    _ind(id="anc_natural_rate", agent="anchors", name="当前实际自然利率 r*", unit="%（年化）",
         terms=[("pseudo", "NaturalRate", 1.0)], annualize=True,
         up="经济能承受的中性利率上升", down="中性利率下降"),
    _ind(id="anc_natural_rate_10y", agent="anchors", name="未来 10 年平均自然利率", unit="%（年化）",
         terms=[("pseudo", "Expected10YearNaturalRate", 1.0)], annualize=True,
         up="长期中性利率上移", down="长期中性利率下移"),
    # ---------------- aggregate
    _ind(id="agg_output_gap", agent="aggregate", name="产出缺口", unit="%",
         terms=[("pseudo", "OutputGap", 1.0)],
         up="经济相对潜在产出走强", down="经济相对潜在产出走弱",
         threshold=1.0, positive="经济偏热", negative="经济偏冷"),
    _ind(id="agg_gdp_growth", agent="aggregate", name="当季人均实际 GDP 增长（模型）", unit="%（年化）",
         terms=[("obs", "obs_gdp", 1.0)], annualize=True,
         up="当季增长估计上调", down="当季增长估计下调"),
    _ind(id="agg_core_pce", agent="aggregate", name="当季核心 PCE 通胀（模型）", unit="%（年化）",
         terms=[("obs", "obs_corepce", 1.0)], annualize=True,
         up="当季通胀估计上调", down="当季通胀估计下调"),
]

# Deviations from the steady-state path for the classic quantities. The steady
# state itself is fixed by the parameters; these deviations are what moves.
STEADY_STATE_DEVIATIONS: list[tuple[str, str, str]] = [
    ("y_t", "产出 Y", "相对稳态增长路径"),
    ("c_t", "消费 C", "相对稳态增长路径"),
    ("i_t", "投资 I", "相对稳态增长路径"),
    ("kbar_t", "资本存量 K", "相对稳态增长路径"),
    ("L_t", "工时 L", "相对稳态"),
    ("w_t", "实际工资 w", "相对稳态增长路径"),
]

# Shock groups for "what drives this" decompositions.
SHOCK_GROUPS: list[tuple[str, str, list[str]]] = [
    ("demand_household", "家庭需求（风险溢价）", ["b_sh"]),
    ("investment", "投资效率", ["μ_sh"]),
    ("government", "政府与外部需求", ["g_sh"]),
    ("technology", "技术", ["ztil_sh", "zp_sh"]),
    ("price_markup", "价格加成（成本推动）", ["λ_f_sh"]),
    ("wage_markup", "工资加成（劳动供给）", ["λ_w_sh"]),
    ("monetary", "货币政策（含前瞻指引）", ["rm_sh"] + [f"rm_shl{i}" for i in range(1, 7)]),
    ("financial", "金融风险", ["σ_ω_sh", "μ_e_sh", "γ_sh"]),
    ("inflation_target", "长期通胀锚", ["π_star_sh"]),
    ("measurement", "测量误差", ["lr_sh", "tfp_sh", "gdpdef_sh", "corepce_sh", "gdp_sh", "gdi_sh"]),
]


@dataclass
class Weights:
    w: np.ndarray       # weight on s_t (already including annualization and horizon)
    c: float            # constant


def indicator_weights(ind: Indicator, b: Bundle) -> Weights:
    n = len(b.states)
    w = np.zeros(n)
    c = 0.0
    for kind, name, coef in ind.terms:
        if kind == "state":
            w[b.state_index(name)] += coef
        elif kind == "pseudo":
            i = b.pseudo.index(name)
            w += coef * b.ZZ_pseudo[i]
            c += coef * b.DD_pseudo[i]
        elif kind == "obs":
            i = b.observables.index(name)
            w += coef * b.ZZ[i]
            c += coef * b.DD[i]
        else:
            raise ValueError(kind)
    if ind.horizon:
        w = w @ np.linalg.matrix_power(b.TTT, ind.horizon)
        # CCC is zero for Model 1002, so expectations need no intercept term.
    if not ind.include_constant:
        c = 0.0
    scale = 4.0 if ind.annualize else 1.0
    return Weights(scale * w, scale * c)


@dataclass
class IndicatorValue:
    indicator: Indicator
    value: float
    sd: float
    contributions: dict[str, float] = field(default_factory=dict)


def evaluate(ind: Indicator, b: Bundle, state: np.ndarray, cov: np.ndarray,
             contributions: np.ndarray | None = None) -> IndicatorValue:
    """``contributions``: (n_groups+1) x n_states, per-group share of ``state``."""
    wt = indicator_weights(ind, b)
    value = float(wt.w @ state + wt.c)
    sd = float(np.sqrt(max(wt.w @ cov @ wt.w, 0.0)))
    contrib = {}
    if contributions is not None:
        for (gid, _, _), row in zip(SHOCK_GROUPS + [("initial", "", [])], contributions):
            contrib[gid] = float(wt.w @ row)
    return IndicatorValue(ind, value, sd, contrib)


def shock_contributions(b: Bundle, smoothed_shocks: np.ndarray, smoothed_states: np.ndarray) -> np.ndarray:
    """Split s_T into the parts driven by each shock group (last period only).

    Returns (n_groups + 1) x n_states; the last row is the remainder from the
    initial state, so rows sum to s_T.
    """
    nT = smoothed_shocks.shape[0]
    n = len(b.states)
    groups = []
    for _, _, names in SHOCK_GROUPS:
        idx = [b.shock_index(s) for s in names if s in b.shocks]
        groups.append(idx)
    acc = np.zeros((len(groups), n))
    for t in range(nT):
        eps = smoothed_shocks[t]
        acc = acc @ b.TTT.T
        for g, idx in enumerate(groups):
            if idx:
                acc[g] += b.RRR[:, idx] @ eps[idx]
    remainder = smoothed_states[-1] - acc.sum(axis=0)
    return np.vstack([acc, remainder])
