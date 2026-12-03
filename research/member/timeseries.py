"""会员信号的时序检验（2011–2021，2010 预热；研究期 IC）。

每个品种的信号先换算成相对自身此前 242 日的分位，再与成员研究相同的品种池、收益标签和
最小样本做截面与逐品种时序 IC。规格与检验族在看到任何结果之前写入 PROTOCOL；不构造仓位。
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
    TIMESERIES_FLOW_EXPERIMENT_META, TIMESERIES_META,
    TS_DIV_DAYS, TS_MIN_HISTORY, TS_WINDOW,
    _load_member_signals, extension_factors,
    market_inputs, member_tables, sticky_flow_breadth, timeseries_factors,
    timeseries_flow_experiment_factors,
)
from research.ic.study import forward_returns, return_matrix
from research.member.extensions import timeseries_summary
from research.member.review import (
    _FONTS, _GRID, _INK, _MUTED, _SURFACE,
    END, HORIZONS, MIN_DAYS, MIN_NAMES, START, evaluate_factors,
)

OUT_NAME = "member_timeseries"
PROTOCOL = {
    "declared": "2026-12-02, at the user's request, before any result of these signals or accounts was computed",
    "seen_before": "Per-symbol time-series IC of raw STICKY_PERSIST_IDENTITY, STICKY_FLOW5 and STICKY_NET_SHARE "
                   "(follow-up outputs), and the null STICKY_Z250, STICKY_CHG20 and crowding results, were seen "
                   "before this declaration. The two signals and the divergence rule were proposed from economic "
                   "arguments, not from a search over windows.",
    "window": f"{START}..{END}; 2010 warm-up; research partition only; no OOS access",
    "universe": "shared member universe (src.data.member_universe). Signals are computed on each symbol's full "
                "factor history, then masked to eligible symbol-days; eligibility never enters the history.",
    "transform": f"TS_x = 2p - 1. p is the mid-rank of today's value among the finite values of the previous "
                 f"{TS_WINDOW} sessions (today excluded); missing unless today is finite and at least "
                 f"{TS_MIN_HISTORY} prior values are finite.",
    "signals": {name: meta["description"] for name, meta in TIMESERIES_META.items()},
    "divergence_price": f"ret{TS_DIV_DAYS} = dominant same-contract close-to-close return compounded over "
                        f"t-{TS_DIV_DAYS - 1}..t, all {TS_DIV_DAYS} days valid; known at the close of t.",
    "labels": "actual-contract open-to-open forward returns, horizons 1/5/10/20, as in the member review",
    "min_names": MIN_NAMES, "min_days": MIN_DAYS,
    "ic_primary": "TS_IDENTITY, TS_FLOW5, TS_FLOW_DIV full-period h10 cross-sectional IC, BH within the 3",
    "ic_full": "3 signals x 4 horizons x 3 periods cross-sectional + per-symbol time-series IC, BH within the family",
    "ic_role": "Predictive-content checks under the shared testing rules. IC is a rank association, not a return "
               "forecast or an account-performance result.",
    "exploratory": True,
}


FLOW_EXPERIMENT_NAME = "flow_experiment"
FLOW_EXPERIMENT_PROTOCOL = {
    "declared": "2026-12-02, after the brainstorming discussion and before computing either signal's IC",
    "seen_before": "Prior STICKY_FLOW, STICKY_FLOW5, TS_FLOW5, raw-factor time-series IC and crowding results. "
                   "The 5/20 acceleration comparison and signed breadth definition were fixed from economic "
                   "arguments, not selected by a parameter search.",
    "window": PROTOCOL["window"],
    "universe": PROTOCOL["universe"],
    "transform": PROTOCOL["transform"],
    "signals": {name: meta["description"] for name, meta in TIMESERIES_FLOW_EXPERIMENT_META.items()},
    "raw_definitions": {
        "flow_acceleration": "Trailing mean STICKY_FLOW over 5 sessions minus its trailing mean over 20 sessions; "
                             "both windows require every daily flow observation.",
        "flow_breadth": "Among sticky seats present in the top-20 long/short holding lists, "
                        "(sum sign(dL) - sum sign(dS)) / (number of expected long-side and short-side records); "
                        "requires at least one sticky record on each side and complete finite changes for every "
                        "expected sticky record; zero changes contribute zero.",
    },
    "labels": PROTOCOL["labels"],
    "min_names": MIN_NAMES, "min_days": MIN_DAYS,
    "ic_primary": "TS_FLOW_ACCEL and TS_FLOW_BREADTH full-period h10 cross-sectional IC, BH within the 2",
    "ic_full": "2 signals x 4 horizons x 3 periods cross-sectional + per-symbol time-series IC, BH within the family",
    "ic_role": "Predictive-content checks only; no account construction or backtests.",
    "exploratory": True,
}


def _build_inputs_with_raw(jobs: int):
    panel = D.load_panel()
    C.assert_no_holdout_dates(panel.date, "时序研究面板")
    panel = panel.loc[panel.symbol.isin(C.COMMODITY_SYMBOLS)].sort_values(["date", "symbol"])
    raw, dominant, eligible = _load_member_signals(
        panel, pd.Timestamp(START), "research", jobs,
        extension=("STICKY_PERSIST_IDENTITY", "STICKY_FLOW5"), raw=True,
    )
    ret1 = panel.pivot(index="date", columns="symbol", values="ret1").reindex(
        index=eligible.index, columns=eligible.columns)
    ts_signals = timeseries_factors(raw["STICKY_PERSIST_IDENTITY"], raw["STICKY_FLOW5"], ret1)
    scores = {name: ts_signals[name].where(eligible).loc[START:END] for name in TIMESERIES_META}
    raw_identity = raw["STICKY_PERSIST_IDENTITY"].where(eligible).loc[START:END]
    bars = D.load_contracts("research")
    returns = return_matrix(dominant, bars.set_index(["contract", "date"])["open"])
    first = next(iter(scores.values()))
    labels = {h: forward_returns(returns, h).reindex_like(first) for h in HORIZONS}
    return scores, labels, raw_identity




def _build_flow_experiment_inputs(jobs: int):
    panel = D.load_panel()
    C.assert_no_holdout_dates(panel.date, "持仓流时序实验面板")
    panel = panel.loc[panel.symbol.isin(C.COMMODITY_SYMBOLS)].sort_values(["date", "symbol"])
    eligible, dominant = D.member_universe(panel, pd.Timestamp(START), "research")

    def one(symbol):
        tables = member_tables(symbol, eligible.index, top20=True, partition="research")
        market = market_inputs(panel, symbol).reindex(eligible.index)
        flow = extension_factors(tables, market, names=("STICKY_FLOW",))["STICKY_FLOW"]
        breadth = sticky_flow_breadth(tables, market)
        return flow, breadth

    symbols = list(eligible.columns)
    parts = Parallel(n_jobs=jobs, prefer="threads")(delayed(one)(symbol) for symbol in symbols)
    flow = pd.DataFrame({symbol: part[0] for symbol, part in zip(symbols, parts)}, index=eligible.index)
    breadth = pd.DataFrame({symbol: part[1] for symbol, part in zip(symbols, parts)}, index=eligible.index)
    signals = timeseries_flow_experiment_factors(flow, breadth)
    scores = {name: value.where(eligible).loc[START:END] for name, value in signals.items()}
    bars = D.load_contracts("research")
    returns = return_matrix(dominant, bars.set_index(["contract", "date"])["open"])
    labels = {h: forward_returns(returns, h).reindex_like(next(iter(scores.values()))) for h in HORIZONS}
    return scores, labels


def _style_axis(ax, grid_axis: str = "y") -> None:
    ax.set_facecolor(_SURFACE)
    ax.grid(axis=grid_axis, color=_GRID, lw=0.7)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#d7e0e6")
    ax.tick_params(length=0, labelsize=9)


def _format_year_axis(ax) -> None:
    import matplotlib.dates as mdates
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_xlim(pd.Timestamp(START), pd.Timestamp(END))


def _matched_identity_tables(raw_identity: pd.DataFrame, ts_identity: pd.DataFrame,
                             labels: dict[int, pd.DataFrame]):
    """在完全相同的有效样本掩码下对比原始 STICKY_PERSIST_IDENTITY 与历史分位 TS_IDENTITY。"""
    common = np.isfinite(raw_identity) & np.isfinite(ts_identity)
    matched = {"RAW_IDENTITY": raw_identity.where(common), "TS_IDENTITY": ts_identity.where(common)}
    meta = {
        "RAW_IDENTITY": {"family": "matched_identity", "sign": 1},
        "TS_IDENTITY": {"family": "matched_identity", "sign": 1},
    }
    summary, daily, ts = evaluate_factors(matched, labels, meta)
    merged = summary.merge(timeseries_summary(ts), on=["factor", "horizon", "period"], how="left")
    return merged, daily, ts




def ts_daily_contributions(scores: dict[str, pd.DataFrame], labels: dict[int, pd.DataFrame],
                           min_days: int = MIN_DAYS) -> pd.DataFrame:
    """逐品种时序 IC 的逐日分解：每个品种在全期有效配对上把信号与标签各自转为秩 z 分数，
    当日贡献为 z_x·z_y；再取当日跨品种均值。各品种全期均值即其时序 Spearman IC，
    因此累计曲线的平均斜率约等于逐品种时序 IC 均值。这是描述性分解，不是可交易信号。"""
    rows = []
    for factor, frame in scores.items():
        for horizon, label in labels.items():
            y_all = label.reindex_like(frame)
            contrib = pd.DataFrame(np.nan, index=frame.index, columns=frame.columns)
            for sym in frame.columns:
                x, y = frame[sym], y_all[sym]
                paired = np.isfinite(x) & np.isfinite(y)
                if int(paired.sum()) < min_days:
                    continue
                rx, ry = x.where(paired).rank(), y.where(paired).rank()
                sx, sy = rx.std(ddof=0), ry.std(ddof=0)
                if sx > 0 and sy > 0:
                    contrib[sym] = ((rx - rx.mean()) / sx) * ((ry - ry.mean()) / sy)
            names = contrib.notna().sum(axis=1)
            ic = contrib.mean(axis=1).where(names.ge(MIN_NAMES))
            rows.append(pd.DataFrame({"date": frame.index, "factor": factor, "horizon": horizon,
                                      "period": "2011-2021", "ic": ic.to_numpy(), "names": names.to_numpy()}))
    return pd.concat(rows, ignore_index=True)


def _plot_matched_mentor(daily: pd.DataFrame, merged: pd.DataFrame, output: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    p21 = daily.loc[daily.period.eq("2011-2021") & daily.horizon.eq(10)]
    sub = merged.loc[merged.period.eq("2011-2021")].set_index(["factor", "horizon"])
    horizons = sorted(HORIZONS)
    series = (("RAW_IDENTITY", "净多占比原值", "#B76569", "-"),
              ("TS_IDENTITY", "净多占比历史分位", "#147D89", "--"))
    with plt.rc_context({**_FONTS, "text.color": _INK, "axes.labelcolor": _MUTED,
                         "xtick.color": _MUTED, "ytick.color": _MUTED}):
        fig, (left, right) = plt.subplots(1, 2, figsize=(13.6, 5.4), facecolor=_SURFACE,
                                          gridspec_kw={"width_ratios": [1.3, 1.0]})
        left.axhline(0, color="#9aa8b2", lw=0.8, zorder=1)
        for fac, label, color, ls in series:
            ic = p21.loc[p21.factor.eq(fac)].set_index("date")["ic"]
            cum = ic.dropna().cumsum()
            left.plot(cum.index, cum, color=color, ls=ls, lw=2.0, solid_capstyle="round", label=label, zorder=3)
        left.set_title("10 日累计时序 IC", loc="left", fontsize=11.5, fontweight="bold", pad=10)
        left.set_ylabel("累计时序 IC", fontsize=9.5)
        left.legend(loc="upper left", frameon=False, fontsize=8.8)
        _style_axis(left, "y")
        _format_year_axis(left)

        y = np.arange(len(horizons))
        for off, (fac, _, color, _) in zip((-0.15, 0.15), series):
            vals = [float(sub.loc[(fac, h), "mean_ts_ic"]) for h in horizons]
            right.barh(y + off, vals, height=0.25, color=color, zorder=3)
            for yi, v in zip(y + off, vals):
                right.annotate(f"{v:+.4f}", (v, yi), xytext=(4 if v >= 0 else -4, 0),
                               textcoords="offset points", ha="left" if v >= 0 else "right",
                               va="center", fontsize=8.0, color=_INK)
        right.axvline(0, color="#9aa8b2", lw=0.8)
        right.set_yticks(y, [f"{h} 日" for h in horizons])
        right.set_ylim(len(horizons) - 0.35, -0.65)
        right.margins(x=0.34)
        right.set_title("逐品种平均时序 IC", loc="left", fontsize=11.5, fontweight="bold", pad=10)
        right.set_ylabel("未来收益窗口", fontsize=9.5)
        right.set_xlabel("平均 Spearman IC", fontsize=9.5)
        _style_axis(right, "x")

        fig.text(0.018, 0.945, "持久粘性席位净多占比的时序 IC · 2011–2021", fontsize=14.5, fontweight="bold")
        fig.tight_layout(rect=(0, 0, 1, 0.91), w_pad=2.8)
        fig.savefig(output, dpi=180, facecolor=_SURFACE)
        plt.close(fig)


def plot_cumulative_ts_ic(ax, daily: pd.DataFrame, series: tuple[tuple[str, str, str, str], ...]) -> None:
    p21 = daily.loc[daily.period.eq("2011-2021") & daily.horizon.eq(10)]
    ax.axhline(0, color="#9aa8b2", lw=0.8, zorder=1)
    for factor, label, color, style in series:
        ic = p21.loc[p21.factor.eq(factor)].set_index("date")["ic"]
        cum = ic.dropna().cumsum()
        ax.plot(cum.index, cum, color=color, ls=style, lw=1.9, solid_capstyle="round", label=label, zorder=3)
    ax.set_title("10 日累计时序 IC", loc="left", fontsize=11.3, fontweight="bold", pad=10)
    ax.set_ylabel("累计时序 IC", fontsize=9.5)
    ax.legend(loc="upper left", frameon=False, fontsize=8.4)
    _style_axis(ax, "y")
    _format_year_axis(ax)


def _plot_ic_and_symbol_detail(daily: pd.DataFrame, sym_ts: pd.DataFrame, output: Path, *,
                               series: tuple[tuple[str, str, str, str], ...], focus: str,
                               title: str, focus_label: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sub = sym_ts.loc[sym_ts.factor.eq(focus) & sym_ts.horizon.eq(10)
                     & sym_ts.period.eq("2011-2021") & sym_ts.ic.notna()].sort_values("ic")
    with plt.rc_context({**_FONTS, "text.color": _INK, "axes.labelcolor": _MUTED,
                         "xtick.color": _MUTED, "ytick.color": _MUTED}):
        fig, (left, right) = plt.subplots(1, 2, figsize=(13.6, 5.6), facecolor=_SURFACE,
                                          gridspec_kw={"width_ratios": [1.15, 1.0]})
        plot_cumulative_ts_ic(left, daily, series)

        y_pos = np.arange(len(sub))
        colors = np.where(sub["ic"].to_numpy() >= 0, "#147D89", "#B76569")
        right.axvline(0, color="#9aa8b2", lw=0.8, zorder=1)
        mean_v = float(sub["ic"].mean())
        pos_pct = float((sub["ic"] > 0).mean())
        right.axvline(mean_v, color="#546874", lw=1.3, ls="--", zorder=2,
                      label=f"均值 {mean_v:+.4f} · 正占比 {pos_pct:.1%}")
        right.hlines(y_pos, sub["ci_low"], sub["ci_high"], color="#c9d3da", lw=1.1, zorder=2)
        right.scatter(sub["ic"], y_pos, c=colors, s=22, zorder=3)
        n_sym = len(sub)
        low = min(0., sub["ic"].min(), sub["ci_low"].min())
        high = max(0., sub["ic"].max(), sub["ci_high"].max())
        width = max(high - low, 0.01)
        x_callout = sub["ic"].max() + 0.1 * width
        for slot, row in enumerate(sub.tail(3).iloc[::-1].itertuples()):
            idx = int(np.flatnonzero(sub["symbol"].to_numpy() == row.symbol)[0])
            y_txt = n_sym - 1 - slot * 4.0
            right.annotate(f"{row.symbol} {row.ic:+.2f}",
                           xy=(row.ic, idx), xytext=(x_callout, y_txt),
                           ha="left", va="center", fontsize=8.0, color=_INK,
                           arrowprops=dict(arrowstyle="-", color="#b5c1c9", lw=0.75, shrinkA=2, shrinkB=3))
        low_row = sub.iloc[0]
        right.annotate(f"{low_row.symbol} {low_row.ic:+.2f}",
                       xy=(low_row.ic, 0), xytext=(-8, -2), textcoords="offset points",
                       ha="right", va="center", fontsize=8.0, color=_INK)
        right.set_yticks([])
        right.set_ylim(-2.5, n_sym + 1.5)
        right.set_xlim(low - 0.12 * width, max(high + 0.05 * width, x_callout + 0.16 * width))
        right.set_xlabel("10 日逐品种时序 IC 与 95% HAC 区间", fontsize=9.2)
        right.set_title(f"{focus_label} · {n_sym} 个品种", loc="left", fontsize=11.3, fontweight="bold", pad=10)
        right.legend(loc="lower right", frameon=False, fontsize=8.4)
        _style_axis(right, "x")

        fig.text(0.018, 0.948, title, fontsize=14.3, fontweight="bold")
        fig.tight_layout(rect=(0, 0, 1, 0.91), w_pad=2.6)
        fig.savefig(output, dpi=180, facecolor=_SURFACE)
        plt.close(fig)




def run_tail_diagnostics(out: Path, scores: dict[str, pd.DataFrame], labels: dict[int, pd.DataFrame],
                         raw_identity: pd.DataFrame, core_ts: pd.DataFrame) -> None:
    """生成原始与分位身份的同样本对照 CSV 与研究期可视化图表（tail_diagnostic/）。"""
    diag_dir = out / "tail_diagnostic"
    diag_dir.mkdir(parents=True, exist_ok=True)
    matched_summary, matched_daily, matched_ts = _matched_identity_tables(
        raw_identity, scores["TS_IDENTITY"], labels)
    matched_summary.to_csv(diag_dir / "matched_ic_summary.csv", index=False)
    matched_ts.to_csv(diag_dir / "matched_symbol_ic.csv", index=False)
    matched_daily.to_csv(diag_dir / "matched_daily_ic.csv", index=False)

    common = np.isfinite(raw_identity) & np.isfinite(scores["TS_IDENTITY"])
    matched_ts_daily = ts_daily_contributions(
        {"RAW_IDENTITY": raw_identity.where(common), "TS_IDENTITY": scores["TS_IDENTITY"].where(common)}, labels)
    core_ts_daily = ts_daily_contributions(scores, {10: labels[10]})
    pd.concat([matched_ts_daily.assign(sample="matched_identity"), core_ts_daily.assign(sample="core")],
              ignore_index=True).to_csv(diag_dir / "timeseries_daily_contrib.csv", index=False)

    _plot_matched_mentor(matched_ts_daily, matched_summary, diag_dir / "identity_ic_mentor.png")

    _plot_ic_and_symbol_detail(
        core_ts_daily, core_ts, diag_dir / "identity_ic_percentile.png",
        series=(("TS_IDENTITY", "持久粘性席位净多占比的历史分位", "#147D89", "--"),
                ("TS_FLOW5", "粘性席位 5 日净持仓流的历史分位", "#8D83B5", "-")),
        focus="TS_IDENTITY", focus_label="净多占比分位", title="净多占比与持仓流的时序 IC · 2011–2021",
    )



def run(out: Path, jobs: int = 8) -> None:
    C.assert_research_only(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "protocol.json").write_text(json.dumps(PROTOCOL, ensure_ascii=False, indent=2), encoding="utf-8")
    scores, labels, raw_identity = _build_inputs_with_raw(jobs)
    summary, daily, ts = evaluate_factors(scores, labels, TIMESERIES_META)
    # Preserve the original three-signal family and its corrections before exporting views.
    symbol_summary = timeseries_summary(ts)
    for filename, table in (("signal_ic.csv", summary), ("daily_ic.csv", daily),
                            ("signal_symbol_ic.csv", ts), ("signal_symbol_summary.csv", symbol_summary)):
        table.to_csv(out / filename, index=False)
    run_tail_diagnostics(out, scores, labels, raw_identity, ts)
    columns = ["factor", "horizon", "mean_ic", "p", "q_primary", "q_all", "days"]
    print(summary.loc[summary.period.eq("2011-2021") & summary.horizon.eq(10), columns].round(5).to_string(index=False))


def run_flow_experiment(out: Path, jobs: int = 8) -> None:
    """Evaluate the predeclared flow-acceleration and signed-breadth IC family."""
    C.assert_research_only(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "protocol.json").write_text(
        json.dumps(FLOW_EXPERIMENT_PROTOCOL, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    scores, labels = _build_flow_experiment_inputs(jobs)
    summary, daily, ts = evaluate_factors(scores, labels, TIMESERIES_FLOW_EXPERIMENT_META)
    symbol_summary = timeseries_summary(ts)
    summary.to_csv(out / "full_signal_ic.csv", index=False)
    daily.to_csv(out / "full_daily_ic.csv", index=False)
    ts.to_csv(out / "full_symbol_ic.csv", index=False)
    symbol_summary.to_csv(out / "full_symbol_summary.csv", index=False)

    primary = summary.loc[summary.horizon.eq(10) & summary.period.eq("2011-2021")]
    symbol_primary = symbol_summary.loc[
        symbol_summary.horizon.eq(10) & symbol_summary.period.eq("2011-2021")
    ]
    primary.merge(symbol_primary, on=["factor", "horizon", "period"], validate="one_to_one").to_csv(
        out / "signal_ic.csv", index=False
    )
    symbol_primary.to_csv(out / "signal_symbol_summary.csv", index=False)
    ts.loc[ts.horizon.eq(10) & ts.period.eq("2011-2021")].to_csv(
        out / "signal_symbol_ic.csv", index=False
    )
    contributions = ts_daily_contributions(scores, {10: labels[10]})
    _plot_ic_and_symbol_detail(
        contributions, ts, out / "flow_experiment_ic.png",
        series=(("TS_FLOW_ACCEL", "净持仓流加速的历史分位", "#8D83B5", "--"),
                ("TS_FLOW_BREADTH", "席位方向广度的历史分位", "#147D89", "-")),
        focus="TS_FLOW_BREADTH", focus_label="方向广度分位", title="持仓流加速与席位方向广度 · 2011–2021",
    )
    columns = ["factor", "mean_ic", "q_primary", "mean_ts_ic", "positive_share", "significant_positive"]
    print(primary.merge(symbol_primary, on=["factor", "horizon", "period"], validate="one_to_one")
          [columns].round(5).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--flow-experiment", action="store_true",
                        help="持仓流加速与席位方向广度时序 IC（FLOW_EXPERIMENT_PROTOCOL）")
    args = parser.parse_args()
    if args.flow_experiment:
        run_flow_experiment(C.study_dir(OUT_NAME) / FLOW_EXPERIMENT_NAME, args.jobs)
    else:
        run(C.study_dir(OUT_NAME), args.jobs)


if __name__ == "__main__":
    main()
