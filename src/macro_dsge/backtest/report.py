"""Figures and tables for the backtest report (docs/backtest.md).

    uv run --group backtest python -m macro_dsge.backtest.report   (figures + results/backtest/ copy)
"""

from __future__ import annotations

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, NullFormatter  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from macro_dsge.agents import INDICATORS, SHOCK_GROUPS  # noqa: E402
from macro_dsge.backtest.params import PARAM_DIR  # noqa: E402
from macro_dsge.backtest.returns import load_returns  # noqa: E402
from macro_dsge.backtest.run import RESULT_DIR, next_month  # noqa: E402
from macro_dsge.paths import PROJECT_ROOT  # noqa: E402

FIG_DIR = PROJECT_ROOT / "docs" / "backtest"
PUBLIC_DIR = PROJECT_ROOT / "results" / "backtest"   # the copy that goes into Git
plt.rcParams.update({
    "font.sans-serif": ["Hiragino Sans GB", "PingFang SC", "Heiti SC", "Arial Unicode MS"],
    "axes.unicode_minus": False, "figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "font.size": 9,
})
COLORS = {"dsge": "#1f5fbf", "raw": "#d98c1f", "bench": "#555555", "alt": "#8a8a8a"}

LABELS = {
    "timing:dsge": "DSGE 学习模型择时", "timing:raw": "原始宏观数据学习模型择时",
    "timing:dsge+raw": "DSGE + 原始数据", "buy_and_hold": "买入持有全市场", "sma10_timing": "10 个月均线择时",
    "rotation:dsge": "DSGE 学习模型行业轮动", "rotation:raw": "原始宏观数据行业轮动",
    "rotation:dsge+raw": "DSGE + 原始数据", "equal_weight_industries": "12 行业等权",
    "momentum_top3": "行业动量前 3",
}


def _wealth(excess: pd.Series, rf: pd.Series) -> pd.Series:
    x = excess.dropna()
    w = (1 + x + rf.reindex(x.index).fillna(0)).cumprod()
    w.index = next_month(pd.DatetimeIndex(w.index))
    start = w.index[0] - pd.offsets.MonthEnd(1)
    return pd.concat([pd.Series([1.0], index=[start]), w])


def _rf(days: pd.DatetimeIndex) -> pd.Series:
    rf = load_returns()["rf"].reindex(next_month(days))
    rf.index = days
    return rf


def fig_wealth(m: pd.DataFrame, keys: list[str], styles: dict, name: str, title: str, weight_key: str | None = None):
    rf = _rf(m.index)
    rows = 2 if weight_key else 1
    fig, axes = plt.subplots(rows, 1, figsize=(7.2, 4.6 if rows == 2 else 3.6), sharex=True,
                             gridspec_kw={"height_ratios": [3, 1]} if rows == 2 else None)
    ax = axes[0] if rows == 2 else axes
    for k in keys:
        w = _wealth(m[k], rf)
        ax.plot(w.index, w.values, label=LABELS.get(k, k), **styles.get(k, {}))
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(base=2))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_ylabel("累计净值（含无风险收益，对数）")
    ax.set_title(title, loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    if weight_key:
        w = m[weight_key].dropna()
        idx = next_month(pd.DatetimeIndex(w.index))
        axes[1].fill_between(idx, 0, w.values, step="pre", color=COLORS["dsge"], alpha=0.35, linewidth=0)
        axes[1].set_ylim(0, 1.05)
        axes[1].set_yticks([0, 1], ["国库券", "股票"])
        axes[1].set_title("DSGE 模型择时的持仓", loc="left", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG_DIR / name)
    plt.close(fig)


def fig_placebo(summary: dict):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for ax, kind, title in zip(axes, ["timing", "rotation"], ["择时（相对买入持有）", "行业轮动（相对等权）"]):
        path = RESULT_DIR / f"placebo_{kind}.csv"
        if not path.exists():
            continue
        dist = pd.read_csv(path).iloc[:, 0]
        actual = summary["variants"][f"{kind}:dsge"]["active"]["info_ratio"]
        p = summary["variants"][f"{kind}:dsge"]["placebo"]["p_value"]
        ax.hist(dist, bins=30, color=COLORS["alt"], alpha=0.7)
        ax.axvline(actual, color=COLORS["dsge"], linewidth=2)
        ax.set_title(f"{title}\n实际 {actual:+.2f}，安慰剂 p = {p:.2f}", loc="left", fontsize=9)
        ax.set_xlabel("年化信息比率")
    axes[0].set_ylabel("安慰剂次数")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "placebo.png")
    plt.close(fig)


def fig_overfit(summary: dict, m: pd.DataFrame):
    v = summary["variants"]["timing:dsge"]
    ins = pd.Series({pd.Timestamp(r["day"]).year: r["r2_in_sample"] for r in v["refits"]})
    pred = m["timing:dsge:pred"].dropna()
    rets = load_returns()
    actual = rets["market_excess"].reindex(next_month(pd.DatetimeIndex(pred.index)))
    actual.index = pred.index
    hist = rets["market_excess"]
    prevailing = pd.Series({d: hist[hist.index <= d.to_period("M").to_timestamp(how="end")].mean() for d in pred.index})
    oos = {}
    for y, idx in pred.groupby(pred.index.year).groups.items():
        a, p, b = actual[idx], pred[idx], prevailing[idx]
        oos[y] = 1 - ((a - p) ** 2).sum() / ((a - b) ** 2).sum()
    oos = pd.Series(oos)
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    ax.bar(ins.index - 0.2, ins.values * 100, width=0.4, color=COLORS["alt"], label="样本内 $R^2$（训练集拟合）")
    ax.bar(oos.index + 0.2, oos.values * 100, width=0.4, color=COLORS["dsge"], label="样本外 $R^2$（下一年，相对历史均值）")
    ax.axhline(0, color="black", linewidth=0.6)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_ylabel("%")
    ax.set_title("DSGE 择时模型：每年重训后的样本内与样本外 $R^2$", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "overfit.png")
    plt.close(fig)
    return ins, oos


NAMES = {f"dsge.{i.id}": i.name for i in INDICATORS} | {f"gapc.{g[0]}": f"产出缺口来源：{g[1]}" for g in SHOCK_GROUPS}


def _feature_label(col: str) -> str:
    """dsge.fin_spread → 中文名；d3.dsge.x → 中文名（3 个月变化）。"""
    if col.startswith("d3."):
        return f"{_feature_label(col[3:])}（3 个月变化）"
    return NAMES.get(col, col.replace("raw.", "原始·"))


def fig_importance():
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.6))
    for ax, kind, title in zip(axes, ["timing", "rotation"], ["择时", "行业轮动"]):
        path = RESULT_DIR / f"importance_{kind}_dsge.csv"
        if not path.exists():
            continue
        imp = pd.read_csv(path, index_col=0).iloc[:, 0]
        imp = imp[~imp.index.str.startswith("is.")].head(10)[::-1]
        ax.barh([_feature_label(i) for i in imp.index], imp.values, color=COLORS["dsge"])
        ax.set_title(f"{title}：最重要的 10 个特征", loc="left", fontsize=9)
        ax.set_xlabel("随机森林特征重要性（各年平均）", fontsize=8)
        ax.tick_params(axis="y", labelsize=7)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "importance.png")
    plt.close(fig)


def fig_params():
    rows = {}
    for f in sorted(PARAM_DIR.glob("mode_????-??-??.json")):     # not the set-aside *.truncated-vintage.json
        d = json.loads(f.read_text())
        rows[f.stem.replace("mode_", "")[:4]] = d["params"] | {"_lp": d["log_posterior"]}
    if not rows:
        return None
    P = pd.DataFrame(rows).T
    show = {"ψ1": "泰勒规则对通胀的反应 ψ1", "ζ_p": "价格粘性 ζp", "σ_σ_ω": "金融风险冲击波动 σσω",
            "ρ_b": "需求冲击持续性 ρb"}
    show = {k: v for k, v in show.items() if k in P.columns}
    fig, axes = plt.subplots(1, len(show), figsize=(7.2, 2.2))
    for ax, (k, label) in zip(np.atleast_1d(axes), show.items()):
        ax.plot(P.index.astype(int), P[k].astype(float), marker="o", markersize=2.5, color=COLORS["dsge"])
        ax.set_title(label, fontsize=8, loc="left")
        ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "params.png")
    plt.close(fig)
    return P


def publish() -> list[str]:
    """Copy the results and the parameter vintages into results/backtest/ (tracked in Git).

    Raw and point-in-time data stay in data/ (some sources do not allow redistribution);
    the 26 model bundles are left out because export_bundle.jl rebuilds them from the modes.
    """
    import shutil

    copied = []
    for sub, src, patterns in [("", RESULT_DIR, ["summary.json", "monthly.csv", "placebo_*.csv",
                                                 "importance_*.csv", "weights_rotation_*.csv"]),
                               ("params", PARAM_DIR, ["mode_*.json", "first_vintage_starts.json",
                                                      "mean_*.json", "draw*_*.json"])]:
        dest = PUBLIC_DIR / sub
        dest.mkdir(parents=True, exist_ok=True)
        for pat in patterns:
            for f in sorted(src.glob(pat)):
                shutil.copy2(f, dest / f.name)
                copied.append(f"{sub}/{f.name}" if sub else f.name)
    return copied


def fig_bond() -> bool:
    """Treasury backtest (backtest/bond.py): wealth of the main variants and the DSGE position."""
    from macro_dsge.backtest.bond import RESULT_DIR as BOND_DIR

    path = BOND_DIR / "monthly.csv"
    if not path.exists():
        return False
    m = pd.read_csv(path, index_col=0, parse_dates=True)
    labels = {"signed_ols:dsge": "DSGE（带方向约束的回归）", "monotone_trees:dsge": "DSGE（单调约束的树模型）",
              "signed_ols:raw": "Fama–Bliss 远期利差（回归）", "tsmom12": "12 个月动量", "buy_and_hold": "一直持有 10 年零息国债"}
    styles = {"signed_ols:dsge": {"color": COLORS["dsge"], "linewidth": 1.6},
              "monotone_trees:dsge": {"color": COLORS["dsge"], "linewidth": 1.0, "linestyle": ":"},
              "signed_ols:raw": {"color": COLORS["raw"], "linewidth": 1.0},
              "tsmom12": {"color": COLORS["alt"], "linewidth": 1.0, "linestyle": "--"},
              "buy_and_hold": {"color": COLORS["bench"], "linewidth": 1.2}}
    rf = _rf(m.index)
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 4.6), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    for k, lab in labels.items():
        w = _wealth(m[k], rf)
        axes[0].plot(w.index, w.values, label=lab, **styles[k])
    axes[0].set_ylabel("累计净值（含无风险收益）")
    axes[0].set_title("国债择时：10 年零息国债 vs 国库券（样本外，扣 3bp 成本）", loc="left", fontsize=10)
    axes[0].legend(frameon=False, fontsize=8)
    w = m["signed_ols:dsge:weight"].dropna()
    axes[1].fill_between(next_month(pd.DatetimeIndex(w.index)), 0, w.values, step="pre",
                         color=COLORS["dsge"], alpha=0.35, linewidth=0)
    axes[1].set_ylim(0, 1.05)
    axes[1].set_yticks([0, 1], ["国库券", "国债"])
    axes[1].set_title("DSGE 回归模型的持仓", loc="left", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "bond.png")
    plt.close(fig)
    return True


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    summary = json.loads((RESULT_DIR / "summary.json").read_text())
    m = pd.read_csv(RESULT_DIR / "monthly.csv", index_col=0, parse_dates=True)
    fig_wealth(m, ["timing:dsge", "timing:raw", "sma10_timing", "buy_and_hold"],
               {"timing:dsge": {"color": COLORS["dsge"], "linewidth": 1.6},
                "timing:raw": {"color": COLORS["raw"], "linewidth": 1.0},
                "sma10_timing": {"color": COLORS["alt"], "linewidth": 1.0, "linestyle": "--"},
                "buy_and_hold": {"color": COLORS["bench"], "linewidth": 1.2}},
               "timing.png", "择时：全市场 vs 国库券（样本外，扣 10bp 成本）", "timing:dsge:weight")
    fig_wealth(m, ["rotation:dsge", "rotation:raw", "momentum_top3", "equal_weight_industries"],
               {"rotation:dsge": {"color": COLORS["dsge"], "linewidth": 1.6},
                "rotation:raw": {"color": COLORS["raw"], "linewidth": 1.0},
                "momentum_top3": {"color": COLORS["alt"], "linewidth": 1.0, "linestyle": "--"},
                "equal_weight_industries": {"color": COLORS["bench"], "linewidth": 1.2}},
               "rotation.png", "行业轮动：12 个行业里每月持有 3 个（样本外，扣 10bp 成本）")
    fig_placebo(summary)
    ins, oos = fig_overfit(summary, m)
    fig_importance()
    P = fig_params()
    fig_bond()
    print("in-sample R2 by refit:", ins.round(3).to_dict())
    print("OOS R2 by year:", oos.round(3).to_dict())
    if P is not None:
        print("log posterior by vintage:", P["_lp"].astype(float).round(1).to_dict())
    print(f"copied {len(publish())} files to {PUBLIC_DIR.relative_to(PROJECT_ROOT)}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
