"""2026-12-03 声明的研究期身份信号与广度确认诊断。

使用相同的流动性池、身份分位、原始粘性席位广度与 RV20。确认条件为两者同号且非零。
IC 主族为两信号的全期 10 日截面 IC，完整族覆盖两信号、四期限、三时段的截面和逐品种 IC。
身份分档的 60 项收益检验另做 BH。账户对照的完整结果见主报告第五节所链接的 CSV。
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src import config as C, data as D
from research.factors.member import (
    extension_factors, market_inputs, member_tables, sticky_flow_breadth, trailing_percentile_signal,
)
from research.ic.statistics import fixed_bh, mean_inference
from research.ic.study import forward_returns, return_matrix
from research.member.extensions import timeseries_summary
from research.member.review import (
    _FONTS, _INK, _MUTED, _SURFACE, END, HORIZONS, MIN_DAYS, MIN_NAMES, PERIODS, START, evaluate_factors,
)
from research.member.timeseries import _style_axis, plot_cumulative_ts_ic, ts_daily_contributions

OUT = C.study_dir("member_timeseries") / "economic_bridge"
NAMES = ("EB_ID_LINEAR", "EB_ID_BREADTH")
META = {name: {"family": "economic_bridge", "sign": 1} for name in NAMES}
BIN_EDGES = (-.6, -.2, .2, .6)


def economic_signals(identity, raw_breadth, ret1):
    """身份连续与广度确认；共同样本只要求身份、原始广度和 RV20 有效。"""
    C.assert_no_holdout_dates(identity.index, "身份与广度输入")
    vol = ret1.reindex_like(identity).rolling(20, min_periods=20).std().clip(lower=.005)
    raw_breadth = raw_breadth.reindex_like(identity)
    common = np.isfinite(identity) & np.isfinite(raw_breadth) & np.isfinite(vol)
    scores = {
        "EB_ID_LINEAR": identity,
        "EB_ID_BREADTH": identity.where((identity * raw_breadth).gt(0), 0.),
    }
    return {name: frame.where(common) for name, frame in scores.items()}, common, vol


def build_inputs(jobs):
    panel = D.load_panel()
    C.assert_no_holdout_dates(panel.date, "身份与广度日面板")
    panel = panel.loc[panel.symbol.isin(C.COMMODITY_SYMBOLS)].sort_values(["date", "symbol"])
    eligible, dominant = D.member_universe(panel, pd.Timestamp(START), "research")

    def one(symbol):
        tables = member_tables(symbol, eligible.index, top20=True, partition="research")
        market = market_inputs(panel, symbol).reindex(eligible.index)
        identity = extension_factors(tables, market, names=("STICKY_PERSIST_IDENTITY",))["STICKY_PERSIST_IDENTITY"]
        return identity, sticky_flow_breadth(tables, market)

    symbols = list(eligible.columns)
    parts = Parallel(n_jobs=jobs, prefer="threads")(delayed(one)(symbol) for symbol in symbols)
    raw_identity = pd.DataFrame({s: part[0] for s, part in zip(symbols, parts)}, index=eligible.index)
    raw_breadth = pd.DataFrame({s: part[1] for s, part in zip(symbols, parts)}, index=eligible.index)
    identity = trailing_percentile_signal(raw_identity)
    ret1 = panel.pivot(index="date", columns="symbol", values="ret1").reindex_like(identity)
    scores, common, _ = economic_signals(identity, raw_breadth, ret1)
    common &= eligible
    scores = {name: value.where(common).loc[START:END] for name, value in scores.items()}
    bars = D.load_contracts("research")
    returns = return_matrix(dominant, bars.set_index(["contract", "date"])["open"])
    labels = {h: forward_returns(returns, h).loc[START:END] for h in HORIZONS}
    return scores, labels, common.loc[START:END]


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


def run(jobs=8):
    C.assert_research_only(OUT)
    OUT.mkdir(parents=True, exist_ok=True)
    print("Loading research-only identity and breadth inputs", flush=True)
    scores, labels, common = build_inputs(jobs)
    print("Evaluating full predeclared IC family", flush=True)
    summary, daily, ts = evaluate_factors(scores, labels, META)
    symbol_summary = timeseries_summary(ts)
    for filename, table in (("full_signal_ic.csv", summary), ("full_daily_ic.csv", daily),
                            ("full_symbol_ic.csv", ts), ("full_symbol_summary.csv", symbol_summary)):
        table.to_csv(OUT / filename, index=False)
    primary = symbol_summary.loc[symbol_summary.period.eq("2011-2021") & symbol_summary.horizon.eq(10)]
    primary = primary.set_index("factor").loc[list(NAMES)].reset_index()
    columns = ["factor", "horizon", "period", "mean_ts_ic", "positive_share", "symbols",
               "significant_positive", "significant_negative"]
    primary[columns].to_csv(OUT / "timeseries_ic.csv", index=False)
    bins, bin_daily = bin_returns(scores, labels)
    bins.to_csv(OUT / "full_bin_returns.csv", index=False)
    bin_daily.to_csv(OUT / "full_bin_daily.csv", index=False)
    primary_bins = bins.loc[bins.period.eq("2011-2021") & bins.horizon.eq(10)]
    primary_bins.to_csv(OUT / "bin_returns.csv", index=False)
    contributions = ts_daily_contributions(scores, {10: labels[10]})
    _plot_breadth_and_bins(contributions, primary_bins, OUT / "breadth_confirmation.png")
    coverage = pd.DataFrame({"date": common.index, "common_names": common.sum(axis=1),
                             "account_eligible": common.sum(axis=1).ge(MIN_NAMES)})
    coverage.to_csv(OUT / "coverage.csv", index=False)
    print(primary[["factor", "mean_ts_ic", "positive_share", "significant_positive",
                   "significant_negative"]].round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=8)
    run(parser.parse_args().jobs)
