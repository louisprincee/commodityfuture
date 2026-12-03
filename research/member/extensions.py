"""当前粘性净多、持仓流与身份因子研究（2011–2021，2010 预热）。
完整检验族保存为 full_*.csv，报告表格和图形仅展示保留因子。

规格、符号与检验族在看到结果之前写入 PROTOCOL。只计算因子与 IC，不构造仓位。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src import config as C
from src import data as D
from research.factors.member import (
    CROWDING_META, EXTENSION_META, FOLLOWUP_META, extension_factors, market_inputs, member_tables,
)
from research.ic.statistics import fixed_bh, mean_inference, rank_corr, rank_residual
from research.ic.study import forward_returns, return_matrix
from research.member.review import (
    END, HORIZONS, MIN_DAYS, MIN_NAMES, PERIODS, START,
    evaluate_factors, plot_redefinition_ic, save_factor_view,
    _FONTS, _INK, _MUTED, _GRID, _SURFACE,
)

OUT_NAME = "member_extensions"
BASELINE = "STICKY_NET_SHARE"
BASELINE_META = {BASELINE: {"family": "baseline", "sign": 1, "description": "Original sticky net share."}}
PROTOCOL = {
    "declared": "2026-11-26, before any extension or 2011-2021 crowding result was computed",
    "window": f"{START}..{END}, 2010 warm-up, research partition only",
    "universe": "shared member universe (src.data.member_universe), top-20 rank tables",
    "labels": "actual-contract open-to-open forward returns, horizons 1/5/10/20",
    "extension_primary": "6 full-period h10 cross-sectional IC tests, BH within the 6",
    "extension_full": "6 factors x 4 horizons x 3 periods XS + per-symbol TS, BH within family",
    "extension_residual_primary": "6 full-period h10 residual IC tests controlling STICKY_NET_SHARE, BH within the 6",
    "crowding_primary": "CROWD1/2/3 reversal sign, full-period h1 and h5 cross-sectional IC (6 tests), BH within the 6",
    "crowding_full": "h1/h5 x 3 periods XS + per-symbol TS, BH within family",
    "min_names": MIN_NAMES, "min_days": MIN_DAYS, "exploratory": True,
    "factors": {name: meta["description"] for name, meta in {**EXTENSION_META, **CROWDING_META}.items()},
}
FOLLOWUP_PROTOCOL = {
    "declared": "2026-11-26, after the extension IC and account results, before any follow-up result was computed",
    "window": PROTOCOL["window"],
    "followup_primary": "STICKY_PERSIST_IDENTITY and STICKY_FLOW5 full-period h10 cross-sectional IC, BH within the 2",
    "followup_full": "2 factors x 4 horizons x 3 periods XS + per-symbol TS, BH within family",
    "followup_residual_primary": "2 full-period h10 residual IC tests controlling STICKY_NET_SHARE, BH within the 2",
    "seat_mask_choice": "intersection of STICKY_PERSIST and STICKY_IDENTITY masks, chosen after a coverage-only check "
                        "(98.6% of symbol-days with a qualifying seat, no returns used)",
    "exploratory": True,
    "factors": {name: meta["description"] for name, meta in FOLLOWUP_META.items()},
}
FOLLOWUP_SERIES = (
    (BASELINE, "原粘性净多（基线）", "#7a8a96"),
    ("STICKY_PERSIST_IDENTITY", "持久长期粘性身份", "#B76569"),
    ("STICKY_FLOW5", "粘性持仓流 · 5 日平滑", "#5B8FA8"),
)
EXTENSION_SERIES = (
    (BASELINE, "原粘性净多（基线）", "#7a8a96"),
    ("STICKY_FLOW", "粘性席位持仓流", "#5B8FA8"),
    ("STICKY_IDENTITY", "长期粘性身份席位", "#6E9C7B"),
)


def build_inputs(jobs: int):
    panel = D.load_panel()
    C.assert_no_holdout_dates(panel.date, "扩展研究面板")
    panel = panel.loc[panel.symbol.isin(C.COMMODITY_SYMBOLS)].sort_values(["date", "symbol"])
    eligible, dominant = D.member_universe(panel, pd.Timestamp(START), "research")
    bars = D.load_contracts("research")
    returns = return_matrix(dominant, bars.set_index(["contract", "date"])["open"])

    names = [BASELINE, *EXTENSION_META, *CROWDING_META, *FOLLOWUP_META]

    def one(symbol):
        tables = member_tables(symbol, eligible.index, top20=True, partition="research")
        market = market_inputs(panel, symbol).reindex(eligible.index)
        return extension_factors(tables, market, returns[symbol], names=tuple(names))

    symbols = list(eligible.columns)
    parts = Parallel(n_jobs=jobs, prefer="threads")(delayed(one)(s) for s in symbols)
    scores = {name: pd.DataFrame({s: part[name] for s, part in zip(symbols, parts)}, index=eligible.index)
              .where(eligible).loc[START:END] for name in names}
    labels = {h: forward_returns(returns, h).reindex_like(scores[BASELINE]) for h in HORIZONS}
    return scores, labels


def residual_incremental(scores: dict[str, pd.DataFrame], labels: dict[int, pd.DataFrame],
                         names=tuple(EXTENSION_META)) -> pd.DataFrame:
    rows = []
    control = scores[BASELINE]
    for name in names:
        residual = rank_residual(scores[name], control, MIN_NAMES)
        for h, label in labels.items():
            ic, n = rank_corr(residual, label.reindex_like(residual), MIN_NAMES)
            for period, (left, right) in PERIODS.items():
                rows.append(dict(factor=name, control=BASELINE, horizon=h, period=period,
                                 avg_names=n.loc[left:right].mean(),
                                 **mean_inference(ic.loc[left:right], max(20, 2 * h), MIN_DAYS)))
    result = pd.DataFrame(rows)
    primary = result.horizon.eq(10) & result.period.eq("2011-2021")
    result["q_primary"] = fixed_bh(result.loc[primary, "p"]).reindex(result.index)
    result["q_all"] = fixed_bh(result.p)
    return result


def timeseries_summary(ts: pd.DataFrame) -> pd.DataFrame:
    """逐品种时序 IC 的横向汇总：均值、可估品种数与 q < 0.05 的正负个数。"""
    usable = ts.loc[ts.ic.notna()]
    grouped = usable.groupby(["factor", "horizon", "period"])
    return pd.DataFrame({
        "mean_ts_ic": grouped.ic.mean(),
        "median_ts_ic": grouped.ic.median(),
        "symbols": grouped.size(),
        "positive_share": grouped.ic.apply(lambda x: x.gt(0).mean()),
        "significant_positive": grouped.apply(lambda x: int((x.q_all.lt(.05) & x.ic.gt(0)).sum()), include_groups=False),
        "significant_negative": grouped.apply(lambda x: int((x.q_all.lt(.05) & x.ic.lt(0)).sum()), include_groups=False),
    }).reset_index()


def plot_crowding_ic(daily: pd.DataFrame, summary: pd.DataFrame,
                     ts_summary: pd.DataFrame, output: Path) -> None:
    """同一输入的 1/5 日截面累计 IC 与截面、时序均值；均沿用预先声明的反转方向。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    series = (("CROWD1", "#147D89"), ("CROWD2", "#B76569"), ("CROWD3", "#8D83B5"))
    daily = daily.loc[daily.period.eq("2011-2021")]
    summary = summary.loc[summary.period.eq("2011-2021")].set_index(["factor", "horizon"])
    ts_summary = ts_summary.loc[ts_summary.period.eq("2011-2021")].set_index(["factor", "horizon"])
    with plt.rc_context({**_FONTS, "text.color": _INK, "axes.labelcolor": _MUTED,
                         "xtick.color": _MUTED, "ytick.color": _MUTED}):
        fig, (left, right) = plt.subplots(1, 2, figsize=(13.6, 5.4), facecolor=_SURFACE,
                                         gridspec_kw={"width_ratios": [1.35, 1.]})
        left.axvspan(daily.date.min(), pd.Timestamp("2016-01-04"), color="#f1efea", lw=0)
        left.axhline(0, color="#b9b7b0", lw=.8)
        for factor, color in series:
            for horizon, style in ((1, "--"), (5, "-")):
                ic = daily.loc[daily.factor.eq(factor) & daily.horizon.eq(horizon)].set_index("date").ic
                cum = ic.dropna().cumsum()
                left.plot(cum.index, cum, color=color, ls=style, lw=1.7, label=f"{factor} · {horizon} 日")
        left.set_title("累计截面 IC · 灰底为 2011–2015", loc="left", fontsize=11.5, fontweight="bold", pad=10)
        left.set_ylabel("累计 IC（逐日相关系数之和）", fontsize=9.5)
        left.legend(frameon=False, fontsize=8.5, ncol=2, loc="lower left")
        left.xaxis.set_major_locator(mdates.YearLocator(2))
        left.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        for offset, (kind, horizon, label, color) in zip((-.27, -.09, .09, .27), (
                ("xs", 1, "截面 · 1 日", "#8D83B5"), ("xs", 5, "截面 · 5 日", "#147D89"),
                ("ts", 1, "时序 · 1 日", "#b8adcf"), ("ts", 5, "时序 · 5 日", "#8ab8bb"))):
            values = [(summary.loc[(name, horizon), "mean_ic"] if kind == "xs"
                       else ts_summary.loc[(name, horizon), "mean_ts_ic"]) for name, _ in series]
            y = np.arange(len(series)) + offset
            right.barh(y, values, height=.16, color=color, label=label)
            for yi, value in zip(y, values):
                right.annotate(f"{value:+.4f}", (value, yi), xytext=(4 if value >= 0 else -4, 0),
                               textcoords="offset points", ha="left" if value >= 0 else "right",
                               va="center", fontsize=8.)
        right.axvline(0, color="#9aa8b2", lw=.8)
        right.set_yticks(range(len(series)), [name for name, _ in series])
        right.invert_yaxis()
        right.margins(x=.65, y=.16)
        right.set_title("全期平均 IC · 截面与时序", loc="left", fontsize=11.5, fontweight="bold", pad=10)
        right.set_xlabel("Spearman IC（时序为逐品种 IC 的均值）", fontsize=9.5)
        right.legend(frameon=False, fontsize=8.5, ncol=2, loc="lower left")
        for ax in (left, right):
            ax.set_facecolor(_SURFACE)
            ax.grid(axis="y" if ax is left else "x", color=_GRID, lw=.7)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["left", "bottom"]].set_color("#d7e0e6")
            ax.tick_params(length=0, labelsize=9)
        fig.text(.018, .95, "拥挤度三因子 · 1 / 5 日截面与时序 IC · 2011–2021", fontsize=14.5, fontweight="bold")
        fig.tight_layout(rect=(0, 0, 1, .91), w_pad=2.8)
        fig.savefig(output, dpi=180, facecolor=_SURFACE)
        plt.close(fig)


def run(out: Path, jobs: int = 8) -> None:
    C.assert_research_only(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "protocol.json").write_text(json.dumps(PROTOCOL, ensure_ascii=False, indent=2))
    scores, labels = build_inputs(jobs)

    extension = {name: scores[name] for name in (BASELINE, *EXTENSION_META)}
    summary, daily, ts = evaluate_factors(extension, labels, {**BASELINE_META, **EXTENSION_META})
    retained = [name for name, _, _ in EXTENSION_SERIES]
    summary = save_factor_view(summary, out, "extension_ic.csv", retained)
    save_factor_view(ts, out, "extension_timeseries_ic.csv", retained)
    save_factor_view(timeseries_summary(ts), out, "extension_timeseries_summary.csv", retained)
    save_factor_view(residual_incremental(scores, labels), out, "extension_residual_ic.csv", retained)
    plot_redefinition_ic(daily, summary, out / "extension_ic.png", series=EXTENSION_SERIES,
                         title="粘性净多扩展因子 · 2011–2021")

    crowd = {name: scores[name] for name in CROWDING_META}
    c_summary, c_daily, c_ts = evaluate_factors(crowd, {h: labels[h] for h in (1, 5)}, CROWDING_META)
    c_ts_summary = timeseries_summary(c_ts)
    c_summary.to_csv(out / "crowding_ic.csv", index=False)
    c_ts.to_csv(out / "crowding_timeseries_ic.csv", index=False)
    c_ts_summary.to_csv(out / "crowding_timeseries_summary.csv", index=False)
    plot_crowding_ic(c_daily, c_summary, c_ts_summary, out / "crowding_ic.png")

    (out / "followup_protocol.json").write_text(json.dumps(FOLLOWUP_PROTOCOL, ensure_ascii=False, indent=2))
    followup = {name: scores[name] for name in (BASELINE, *FOLLOWUP_META)}
    f_summary, f_daily, f_ts = evaluate_factors(followup, labels, {**BASELINE_META, **FOLLOWUP_META})
    f_summary.to_csv(out / "followup_ic.csv", index=False)
    f_ts.to_csv(out / "followup_timeseries_ic.csv", index=False)
    timeseries_summary(f_ts).to_csv(out / "followup_timeseries_summary.csv", index=False)
    residual_incremental(scores, labels, tuple(FOLLOWUP_META)).to_csv(out / "followup_residual_ic.csv", index=False)
    plot_redefinition_ic(f_daily, f_summary, out / "followup_ic.png", series=FOLLOWUP_SERIES,
                         title="持久长期粘性身份与持仓流 · 2011–2021", bar_legend="upper right")

    columns = ["factor", "horizon", "mean_ic", "p", "q_primary", "q_all", "days"]
    for table in (summary, f_summary):
        print(table.loc[table.period.eq("2011-2021") & table.horizon.eq(10), columns].round(5).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    run(C.study_dir(OUT_NAME), args.jobs)


if __name__ == "__main__":
    main()
