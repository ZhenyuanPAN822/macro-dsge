"""Figures and the public copy of the results for docs/dsge_value.md.

    uv run --group backtest python -m macro_dsge.backtest.value_report
"""

from __future__ import annotations

import json
import shutil
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from macro_dsge.backtest.origins import OUT_DIR  # noqa: E402
from macro_dsge.paths import PROJECT_ROOT  # noqa: E402

FIG_DIR = PROJECT_ROOT / "docs" / "dsge_value"
PUBLIC_DIR = PROJECT_ROOT / "results" / "dsge_value"
PUBLIC_FILES = ["forecast_results.json", "states_results.json", "returns_results.json", "returns_power.json",
                "returns_size.json", "forecasts.csv", "reliability_series.csv", "returns_quarterly.csv",
                "origins_meta.json"]
plt.rcParams.update({
    "font.sans-serif": ["Hiragino Sans GB", "PingFang SC", "Heiti SC", "Arial Unicode MS"],
    "axes.unicode_minus": False, "figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "font.size": 9, "lines.linewidth": 1.6,
})
# Categorical palette, fixed order (checked for colour-blind separation on a white surface).
BLUE, ORANGE, TEAL, VIOLET, GREY, INK = "#1f5fbf", "#d98c1f", "#2a9d8f", "#8a4fb5", "#8a8a8a", "#333333"
TARGET_NAMES = {"gdp": "实际 GDP 增长", "corepce": "核心 PCE 通胀", "ffr": "联邦基金利率"}
BENCH = {"naive": ("简单外推", GREY), "ar": ("AR", ORANGE), "bvar": ("BVAR", TEAL)}


def _save(fig, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / name, dpi=150)
    plt.close(fig)


def _ratio(cell: dict, bench: str, ex_covid: bool) -> float:
    return (cell["ex_covid"] if ex_covid else cell)["vs"][bench]["ratio"]


def fig_forecast(res: dict) -> None:
    same, spf = res["first_release"]["same_info"], res["first_release"]["spf"]
    fig, axes = plt.subplots(2, 3, figsize=(9.6, 5.8), sharey=True, sharex=True)
    for row, (ex, row_title) in enumerate(((False, "全部季度"), (True, "去掉疫情季度"))):
        for ax, target in zip(axes[row], TARGET_NAMES):
            cells = {int(k.split(".h")[1]): v for k, v in same.items() if k.startswith(target + ".")}
            hs = sorted(cells)
            pos = {h: i for i, h in enumerate(hs)}
            ax.axhline(1.0, color=INK, linewidth=0.8)
            for bench, (label, color) in BENCH.items():
                ax.plot([pos[h] for h in hs], [_ratio(cells[h], bench, ex) for h in hs], marker="o", markersize=5,
                        color=color, label=f"对 {label}（同一信息集）")
            scells = {int(k.split(".h")[1]): v for k, v in spf.items() if k.startswith(target + ".")}
            if scells:
                sh = sorted(scells)
                ax.plot([pos[h] for h in sh], [_ratio(scells[h], "spf", ex) for h in sh], marker="s", markersize=5,
                        color=VIOLET, linestyle="--", label="每日口径对 SPF")
            ax.set_xticks(range(len(hs)), [f"{h}" for h in hs])
            ax.set_title(f"{TARGET_NAMES[target]}：{row_title}", loc="left", fontsize=10)
        axes[row][0].set_ylabel("DSGE 的 RMSE ÷ 对手的 RMSE")
    for ax in axes[1]:
        ax.set_xlabel("提前的季度数（0 = 当季）")
    handles, labels = axes[0][0].get_legend_handles_labels()
    axes[0][2].legend(handles, labels, frameon=False, fontsize=8, loc="upper right")
    axes[1][2].text(0.98, 0.95, "低于 1：DSGE 更准", transform=axes[1][2].transAxes, fontsize=8, color=INK,
                    ha="right", va="top")
    _save(fig, "forecast.png")


def fig_gap() -> None:
    s = pd.read_csv(OUT_DIR / "reliability_series.csv", index_col=0, parse_dates=True)
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 4.8), sharex=True)
    for ax, sid, title in ((axes[0], "agg_output_gap", "模型的产出缺口"), (axes[1], "hp_gap", "HP 滤波的产出缺口（对照）")):
        ax.axhline(0, color=INK, linewidth=0.8)
        ax.plot(s.index, s[f"{sid}.final"], color=BLUE, label="事后估计（今天的数据和参数）")
        ax.plot(s.index, s[f"{sid}.realtime"], color=ORANGE, label="实时估计（当时的数据和参数）")
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_ylabel("%")
    axes[0].legend(frameon=False, fontsize=8)
    _save(fig, "gap.png")


def fig_tfp() -> None:
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 5.0), sharex=True, sharey=True)
    for ax, name, label in ((axes[0], "unadjusted", "Fernald 实测 TFP（未调整利用率）"),
                            (axes[1], "utilization_adjusted", "Fernald 实测 TFP（调整利用率后）")):
        d = pd.read_csv(OUT_DIR / f"tfp_{name}.csv", index_col=0, parse_dates=True).rolling(4).mean().dropna()
        ax.axhline(0, color=INK, linewidth=0.8)
        ax.plot(d.index, d["fernald"], color=GREY, label=label)
        ax.plot(d.index, d["model"], color=BLUE, label="模型推断（没看过 TFP 数据）")
        ax.set_ylabel("季度 %，4 季移动平均")
        ax.legend(frameon=False, fontsize=8, loc="lower left", ncols=2)
    axes[0].set_title("技术增长：模型的推断与实测（模型观测量的单位）", loc="left", fontsize=10)
    _save(fig, "tfp.png")


def fig_returns() -> None:
    m = pd.read_csv(OUT_DIR / "returns_quarterly.csv", index_col=0, parse_dates=True)
    styles = {"dsge": ("DSGE 变量", BLUE), "raw": ("不经模型的对照变量", ORANGE), "dsge+raw": ("两者合用", TEAL)}
    ticks = {"stock": [0.75, 1, 2, 4, 8], "bond": [1, 1.5, 2, 3, 4]}
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6))
    for ax, asset, title in ((axes[0], "stock", "美股择时"), (axes[1], "bond", "10 年国债择时")):
        bill = m[f"{asset}:bill"]
        hold = m[f"{asset}:buy_and_hold"].dropna()
        idx = hold.index + pd.offsets.MonthEnd(7)            # end of the holding period of each row
        same = True
        for name, (label, color) in styles.items():
            x = m[f"{asset}.{name}:strategy"].reindex(hold.index)
            same = same and bool((m[f"{asset}.{name}:weight"].reindex(hold.index) == 1).all())
            ax.plot(idx, (1 + x + bill.reindex(hold.index)).cumprod(), color=color, label=label)
        ax.plot(idx, (1 + hold + bill.reindex(hold.index)).cumprod(), color=INK, linewidth=1.2, label="一直持有")
        ax.set_yscale("log")
        ax.set_yticks(ticks[asset], [f"{t:g}" for t in ticks[asset]])
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_title(title, loc="left", fontsize=10)
        if same:
            ax.text(0.03, 0.95, "三个变体的预测始终为正，一直满仓，\n四条线重合", transform=ax.transAxes,
                    fontsize=8, color=INK, va="top")
    axes[0].set_ylabel("累计净值（含无风险收益，对数）")
    axes[1].legend(frameon=False, fontsize=8, loc="upper left")
    _save(fig, "returns.png")


def copy_public() -> None:
    PUBLIC_DIR.mkdir(parents=True, exist_ok=True)
    for name in PUBLIC_FILES:
        if (OUT_DIR / name).exists():
            shutil.copy2(OUT_DIR / name, PUBLIC_DIR / name)


def main() -> int:
    fig_forecast(json.loads((OUT_DIR / "forecast_results.json").read_text()))
    fig_gap()
    fig_tfp()
    fig_returns()
    copy_public()
    print(f"figures → {FIG_DIR}, results → {PUBLIC_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
