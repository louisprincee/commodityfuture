"""检验会员信号的时序 IC，涵盖持仓流加速和方向广度。另计算身份分位的五档未来收益。"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src import config as C
from src import data as D
from research.factors.member import (
    TIMESERIES_FLOW_EXPERIMENT_META, TIMESERIES_META,
    breadth_confirmed, load_member_history, timeseries_factors,
    timeseries_flow_experiment_factors, trailing_percentile_signal,
)
from research.ic.statistics import fixed_bh, mean_inference
from research.ic.labels import forward_returns, return_matrix
from research.member.review import (
    _FONTS, _GRID, _INK, _MUTED, _SURFACE,
    END, HORIZONS, MIN_DAYS, MIN_NAMES, PERIODS, START, evaluate_factors, timeseries_summary,
)

OUT_NAME = "member_timeseries"
INPUT_NAMES = ("STICKY_PERSIST_IDENTITY", "STICKY_FLOW5", "STICKY_FLOW", "STICKY_FLOW_BREADTH")
BREADTH_NAMES = ("EB_ID_LINEAR", "EB_ID_BREADTH")
BREADTH_META = {name: {"family": "economic_bridge", "sign": 1} for name in BREADTH_NAMES}
BIN_EDGES = (-.6, -.2, .2, .6)
def _prepare(out: Path) -> None:
    C.assert_research_only(out)
    out.mkdir(parents=True, exist_ok=True)


def build_inputs(jobs: int):
    """研究期会员因子完整历史、品种池、同合约收盘收益与开盘到开盘未来收益标签。"""
    panel = D.load_panel()
    C.assert_no_holdout_dates(panel.date, "时序研究面板")
    panel = panel.loc[panel.symbol.isin(C.COMMODITY_SYMBOLS)].sort_values(["date", "symbol"])
    raw, dominant, eligible = load_member_history(panel, pd.Timestamp(START), jobs, "research", INPUT_NAMES)
    ret1 = panel.pivot(index="date", columns="symbol", values="ret1").reindex(
        index=eligible.index, columns=eligible.columns)
    bars = D.load_contracts("research")
    returns = return_matrix(dominant, bars.set_index(["contract", "date"])["open"])
    frame = eligible.loc[START:END]
    labels = {h: forward_returns(returns, h).reindex_like(frame) for h in HORIZONS}
    return raw, eligible, ret1, labels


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



def economic_signals(identity, raw_breadth, ret1):
    """身份连续与广度确认；共同样本只要求身份、原始广度和 RV20 有效。"""
    C.assert_no_holdout_dates(identity.index, "身份与广度输入")
    vol = ret1.reindex_like(identity).rolling(20, min_periods=20).std().clip(lower=.005)
    raw_breadth = raw_breadth.reindex_like(identity)
    common = np.isfinite(identity) & np.isfinite(raw_breadth) & np.isfinite(vol)
    scores = {"EB_ID_LINEAR": identity, "EB_ID_BREADTH": breadth_confirmed(identity, raw_breadth)}
    return {name: frame.where(common) for name, frame in scores.items()}, common, vol


def bin_returns(scores, labels):
    """Descriptive fixed-bin forward returns; these are not account returns."""
    rows, daily = [], []
    frame = scores["EB_ID_LINEAR"]
    buckets = pd.DataFrame(np.digitize(frame, BIN_EDGES), index=frame.index, columns=frame.columns)
    for h, label in labels.items():
        outcome = label.reindex_like(frame)
        for bucket in range(5):
            values = outcome.where(buckets.eq(bucket) & frame.notna())
            series = values.mean(axis=1)
            daily.append(pd.DataFrame({"date": frame.index, "factor": "EB_ID_LINEAR", "horizon": h,
                                       "bucket": bucket + 1, "return": series, "names": values.count(axis=1)}))
            for period, (left, right) in PERIODS.items():
                stat = mean_inference(series.loc[left:right], max(20, 2 * h), MIN_DAYS)
                stat["mean_return"] = stat.pop("mean_ic")
                rows.append(dict(factor="EB_ID_LINEAR", horizon=h, bucket=bucket + 1, period=period, **stat))
    result = pd.DataFrame(rows)
    result["q_all"] = fixed_bh(result.p)
    return result, pd.concat(daily, ignore_index=True)


def _plot_breadth_and_bins(contributions: pd.DataFrame, bins: pd.DataFrame, output: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    bins = bins.sort_values("bucket")
    mean = bins.mean_return
    errors = np.vstack([mean - bins.ci_low, bins.ci_high - mean])
    series = (("EB_ID_LINEAR", "净多占比历史分位", "#147D89", "--"),
              ("EB_ID_BREADTH", "广度确认后的净多占比分位", "#8D83B5", "-"))
    percentile_edges = (np.array((-1., *BIN_EDGES, 1.)) + 1.) / 2.
    tick_labels = [f"{lower:.0%}–{upper:.0%}" for lower, upper in zip(percentile_edges[:-1], percentile_edges[1:])]
    with plt.rc_context({**_FONTS, "text.color": _INK, "axes.labelcolor": _MUTED,
                         "xtick.color": _MUTED, "ytick.color": _MUTED}):
        fig, (left, right) = plt.subplots(1, 2, figsize=(13.6, 5.6), facecolor=_SURFACE,
                                          gridspec_kw={"width_ratios": [1.15, 1.0]})
        plot_cumulative_ts_ic(left, contributions, series)
        right.axhline(0, color="#9aa8b2", lw=0.8, zorder=1)
        right.bar(bins.bucket, mean, width=0.55, color=np.where(mean.ge(0), "#147D89", "#B76569"),
                  yerr=errors, error_kw={"ecolor": "#546874", "capsize": 4, "elinewidth": 1.15}, zorder=3)
        right.set_xticks(bins.bucket, tick_labels)
        right.set_xlabel("净多占比历史分位", fontsize=9.5)
        right.set_ylabel("平均收益（95% HAC 区间）", fontsize=9.5)
        right.yaxis.set_major_formatter(PercentFormatter(1., decimals=2))
        right.set_title("10 日未来收益", loc="left", fontsize=11.3, fontweight="bold", pad=10)
        _style_axis(right)

        fig.text(0.018, 0.948, "广度确认与净多占比分档收益 · 2011–2021", fontsize=14.3, fontweight="bold")
        fig.tight_layout(rect=(0, 0, 1, 0.91), w_pad=2.6)
        fig.savefig(output, dpi=180, facecolor=_SURFACE)
        plt.close(fig)


def run_core(out: Path, inputs) -> None:
    raw, eligible, ret1, labels = inputs
    _prepare(out)
    ts_signals = timeseries_factors(raw["STICKY_PERSIST_IDENTITY"], raw["STICKY_FLOW5"], ret1)
    scores = {name: ts_signals[name].where(eligible).loc[START:END] for name in TIMESERIES_META}
    raw_identity = raw["STICKY_PERSIST_IDENTITY"].where(eligible).loc[START:END]
    summary, daily, ts = evaluate_factors(scores, labels, TIMESERIES_META)
    # Preserve the original three-signal family and its corrections before exporting views.
    symbol_summary = timeseries_summary(ts)
    for filename, table in (("signal_ic.csv", summary), ("daily_ic.csv", daily),
                            ("signal_symbol_ic.csv", ts), ("signal_symbol_summary.csv", symbol_summary)):
        table.to_csv(out / filename, index=False)
    run_tail_diagnostics(out, scores, labels, raw_identity, ts)
    columns = ["factor", "horizon", "mean_ic", "p", "q_primary", "q_all", "days"]
    print(summary.loc[summary.period.eq("2011-2021") & summary.horizon.eq(10), columns].round(5).to_string(index=False))


def run_flow(out: Path, inputs) -> None:
    """Evaluate the predeclared flow-acceleration and signed-breadth IC family."""
    raw, eligible, _, labels = inputs
    _prepare(out)
    signals = timeseries_flow_experiment_factors(raw["STICKY_FLOW"], raw["STICKY_FLOW_BREADTH"])
    scores = {name: value.where(eligible).loc[START:END] for name, value in signals.items()}
    summary, daily, ts = evaluate_factors(scores, labels, TIMESERIES_FLOW_EXPERIMENT_META)
    symbol_summary = timeseries_summary(ts)
    summary.to_csv(out / "full_signal_ic.csv", index=False)
    daily.to_csv(out / "full_daily_ic.csv", index=False)
    ts.to_csv(out / "full_symbol_ic.csv", index=False)
    symbol_summary.to_csv(out / "full_symbol_summary.csv", index=False)

    primary = summary.loc[summary.horizon.eq(10) & summary.period.eq("2011-2021")]
    symbol_primary = symbol_summary.loc[symbol_summary.horizon.eq(10) & symbol_summary.period.eq("2011-2021")]
    merged = primary.merge(symbol_primary, on=["factor", "horizon", "period"], validate="one_to_one")
    merged.to_csv(out / "signal_ic.csv", index=False)
    symbol_primary.to_csv(out / "signal_symbol_summary.csv", index=False)
    ts.loc[ts.horizon.eq(10) & ts.period.eq("2011-2021")].to_csv(out / "signal_symbol_ic.csv", index=False)
    contributions = ts_daily_contributions(scores, {10: labels[10]})
    _plot_ic_and_symbol_detail(
        contributions, ts, out / "flow_experiment_ic.png",
        series=(("TS_FLOW_ACCEL", "净持仓流加速的历史分位", "#8D83B5", "--"),
                ("TS_FLOW_BREADTH", "席位方向广度的历史分位", "#147D89", "-")),
        focus="TS_FLOW_BREADTH", focus_label="方向广度分位", title="持仓流加速与席位方向广度 · 2011–2021",
    )
    columns = ["factor", "mean_ic", "q_primary", "mean_ts_ic", "positive_share", "significant_positive"]
    print(merged[columns].round(5).to_string(index=False))


def run_breadth(out: Path, inputs) -> None:
    raw, eligible, ret1, labels = inputs
    _prepare(out)
    identity = trailing_percentile_signal(raw["STICKY_PERSIST_IDENTITY"])
    scores, common, _ = economic_signals(identity, raw["STICKY_FLOW_BREADTH"], ret1)
    common = (common & eligible).loc[START:END]
    scores = {name: value.loc[START:END].where(common) for name, value in scores.items()}
    summary, daily, ts = evaluate_factors(scores, labels, BREADTH_META)
    symbol_summary = timeseries_summary(ts)
    for filename, table in (("full_signal_ic.csv", summary), ("full_daily_ic.csv", daily),
                            ("full_symbol_ic.csv", ts), ("full_symbol_summary.csv", symbol_summary)):
        table.to_csv(out / filename, index=False)
    primary = symbol_summary.loc[symbol_summary.period.eq("2011-2021") & symbol_summary.horizon.eq(10)]
    primary = primary.set_index("factor").loc[list(BREADTH_NAMES)].reset_index()
    columns = ["factor", "horizon", "period", "mean_ts_ic", "positive_share", "symbols",
               "significant_positive", "significant_negative"]
    primary[columns].to_csv(out / "timeseries_ic.csv", index=False)
    bins, bin_daily = bin_returns(scores, labels)
    bins.to_csv(out / "full_bin_returns.csv", index=False)
    bin_daily.to_csv(out / "full_bin_daily.csv", index=False)
    primary_bins = bins.loc[bins.period.eq("2011-2021") & bins.horizon.eq(10)]
    primary_bins.to_csv(out / "bin_returns.csv", index=False)
    contributions = ts_daily_contributions(scores, {10: labels[10]})
    _plot_breadth_and_bins(contributions, primary_bins, out / "breadth_confirmation.png")
    coverage = pd.DataFrame({"date": common.index, "common_names": common.sum(axis=1),
                             "account_eligible": common.sum(axis=1).ge(MIN_NAMES)})
    coverage.to_csv(out / "coverage.csv", index=False)
    print(primary[["factor", "mean_ts_ic", "positive_share", "significant_positive",
                   "significant_negative"]].round(5).to_string(index=False), flush=True)


STUDIES = {"core": (run_core, ""), "flow": (run_flow, "flow_experiment"), "breadth": (run_breadth, "economic_bridge")}


def main() -> None:
    parser = argparse.ArgumentParser(description="运行会员持仓时序 IC 与未来收益诊断。")
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--study", choices=["all", *STUDIES], default="all")
    args = parser.parse_args()
    inputs = build_inputs(args.jobs)
    for name in STUDIES if args.study == "all" else [args.study]:
        study, folder = STUDIES[name]
        study(C.study_dir(OUT_NAME) / folder, inputs)


if __name__ == "__main__":
    main()
