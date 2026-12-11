"""会员持仓信号与主次力 carry 的关系，沿用 momentum 诊断的三段样本。

数据源为上级目录 backtest_cta_pack 中的 CTA 账本及会员日输入，
carry 使用本仓库研究期与样本外分区缓存的米筐 main_sub roll yield。
运行：python -m research.member.carry [--source-root PATH] [--output PATH]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from research.ic.statistics import fixed_bh, mean_inference, rank_corr, rank_residual
from research.member.momentum import forward_sum, hac_regression
from src import config as C
from strategies.momentum import momentum_weights

START = pd.Timestamp("2011-01-05")
RESEARCH_END = pd.Timestamp("2021-12-31")
OOS_START = pd.Timestamp("2022-01-01")
OOS_END = pd.Timestamp("2025-12-31")
END = OOS_END
WARMUP_START = pd.Timestamp("2010-01-04")
PERIODS = {
    "2011–2021": (START, RESEARCH_END),
    "2022–2025": (OOS_START, OOS_END),
    "2011–2025": (START, OOS_END),
}
MEMBER_SIGNALS = {
    "持久身份": "identity",
    "5 日持仓流": "flow",
}
BOOKS = {
    "persist_identity_flow_veto": "持久身份 + 持仓流否决",
    "persist_identity": "持久身份",
    "ts_id_breadth_active_10d": "时序：身份分位 + 广度确认",
}
FEE = 0.00025
HORIZON = 10
HAC_LAGS = 10


def load_carry(index: pd.DatetimeIndex, symbols: list[str], partition: str) -> pd.DataFrame:
    """读取指定分区的主次力 carry，不跨品种或日期填补。"""
    if partition not in ("research", "oos"):
        raise ValueError(f"未知 carry 分区: {partition}")
    root = C.daily_dir(partition) / "roll_yield"
    if partition == "research":
        C.assert_research_only(root)
    frames = []
    for symbol in symbols:
        path = root / f"{symbol}_main_sub.pkl"
        if not path.exists():
            continue
        if partition == "research":
            C.assert_research_only(path)
        frame = pd.read_pickle(path)
        if frame.empty:
            continue
        if "annualized_yield" not in frame:
            raise ValueError(f"{path} 缺少 annualized_yield")
        series = frame.xs(symbol, level="underlying_symbol")["annualized_yield"]
        frames.append(series.rename(symbol))
    if not frames:
        raise FileNotFoundError(f"研究分区没有 main_sub carry 缓存: {root}")
    carry = pd.concat(frames, axis=1).sort_index()
    if carry.index.has_duplicates:
        raise ValueError("main_sub carry 存在重复品种日")
    if partition == "research":
        C.assert_no_holdout_dates(carry.index, "研究期 main_sub carry")
    else:
        C.assert_oos_dates(carry.index, "样本外 main_sub carry")
    return carry.reindex(index=index, columns=symbols)


def load_inputs(source_root: Path):
    results = source_root / "results" / "original_weight"
    income_path = results / "persist_identity_flow_veto_100_[1]" / "income" / "income_2011.pkl"
    input_path = source_root / "data" / "member_daily_input.pkl"
    if not income_path.is_file() or not input_path.is_file():
        raise FileNotFoundError(f"CTA source package is incomplete: {source_root}")

    income = pd.read_pickle(income_path).loc[WARMUP_START:END]
    dates = pd.DatetimeIndex(income.index)
    research_dates = dates[dates <= RESEARCH_END]
    oos_dates = dates[dates >= OOS_START]
    C.assert_no_holdout_dates(research_dates, "CTA 研究期账本")
    C.assert_oos_dates(oos_dates, "CTA 样本外账本")
    symbols = [
        symbol for symbol in income.columns.get_level_values(0).unique()
        if symbol not in ("PORTFOLIO", "EC")
    ]
    member = pd.read_pickle(input_path).loc[WARMUP_START:END]
    C.assert_no_holdout_dates(member.index[member.index <= RESEARCH_END], "CTA 研究期会员输入")
    C.assert_oos_dates(member.index[member.index >= OOS_START], "CTA 样本外会员输入")
    member = member.reindex(index=dates)
    primary_return = member.xs("member_primary_return", axis=1, level=1).reindex(columns=symbols)
    turnover = member.xs("member_turnover", axis=1, level=1).reindex(columns=symbols)
    volume = member.xs("member_primary_volume", axis=1, level=1).reindex(columns=symbols)
    eligible = (
        turnover.rolling(242, min_periods=242).median().ge(500_000_000)
        & volume.gt(0)
        & np.isfinite(primary_return)
    )
    diagnostic_path = Path(__file__).resolve().parents[2] / "runs" / "strategies" / "cta_member" / "research_inputs.npz"
    if not diagnostic_path.is_file():
        raise FileNotFoundError(f"missing frozen member diagnostic inputs: {diagnostic_path}")
    with np.load(diagnostic_path) as diagnostic:
        diagnostic_dates = pd.DatetimeIndex(pd.to_datetime(diagnostic["dates"]))
        diagnostic_symbols = diagnostic["symbols"].tolist()
        if not dates.equals(diagnostic_dates) or symbols != diagnostic_symbols:
            raise ValueError("frozen member diagnostic inputs do not match the CTA ledger")
        diagnostic_eligible = pd.DataFrame(
            diagnostic["eligible"], index=dates, columns=symbols
        ).astype(bool)
        if not eligible.equals(diagnostic_eligible):
            raise ValueError("frozen member eligibility does not match the CTA daily input")
        member_signals = {
            name: pd.DataFrame(
                diagnostic[column], index=dates, columns=symbols
            ).where(eligible)
            for name, column in MEMBER_SIGNALS.items()
        }
        open_return = pd.DataFrame(
            diagnostic["open_return"], index=dates, columns=symbols
        )
    carry_research = load_carry(research_dates, symbols, "research")
    carry_oos = load_carry(oos_dates, symbols, "oos")
    carry = pd.concat([carry_research, carry_oos]).reindex(index=dates, columns=symbols)
    carry = carry.where(eligible)
    day_return = income.xs("day_ret", axis=1, level=1).reindex(columns=symbols)
    return income, primary_return, eligible, carry, day_return, member_signals, open_return


def portfolio_returns(score, eligible, primary_return, day_return):
    """沿用既定 10 日持有、目标乘数 2、20% 单品种上限及万 2.5 费用。"""
    rows = []
    weights = {}
    for kind in ("CS", "TS"):
        weight = momentum_weights(score, primary_return, eligible, kind=kind)
        turnover = weight.diff().abs().sum(axis=1)
        turnover.iloc[0] = weight.iloc[0].abs().sum()
        net = (weight * day_return).sum(axis=1) - FEE * turnover
        weights[kind] = weight
        rows.append((kind, net))
    return weights, pd.DataFrame({kind: net for kind, net in rows})


def member_signal_ics(signal: pd.DataFrame, carry: pd.DataFrame, label: pd.DataFrame):
    """Return raw and carry-residualized member-signal ICs on one common sample."""
    common = np.isfinite(signal) & np.isfinite(carry) & np.isfinite(label)
    raw = rank_corr(signal.where(common), label.where(common), 8)[0]
    residual = rank_residual(signal.where(common), carry.where(common), 8)
    incremental = rank_corr(residual, label.where(common), 8)[0]
    return raw, incremental


def fit(source_root: Path, output: Path) -> None:
    C.assert_research_only(output)
    income, primary_return, eligible, carry, day_return, member_signals, open_return = load_inputs(source_root)
    dates = income.index
    active = carry.loc[START:END]

    carry_weights, carry_returns = portfolio_returns(carry, eligible, primary_return, day_return)
    benchmark_rows = []
    for period, (start, end) in PERIODS.items():
        for kind, full_returns in carry_returns.items():
            returns = full_returns.loc[start:end]
            weight = carry_weights[kind].loc[start:end]
            volatility = returns.std(ddof=1)
            nav = (1 + returns).cumprod()
            benchmark_rows.append({
                "period": period,
                "book": "截面 carry" if kind == "CS" else "时序 carry",
                "days": int(returns.count()),
                "net_ann": returns.mean() * C.TRADING_DAYS_PER_YEAR,
                "sharpe": (
                    returns.mean() / volatility * np.sqrt(C.TRADING_DAYS_PER_YEAR)
                    if volatility > 0 else np.nan
                ),
                "max_drawdown": (nav / nav.cummax().clip(lower=1) - 1).min(),
                "avg_gross": weight.abs().sum(axis=1).mean(),
                "avg_turnover": weight.diff().abs().sum(axis=1).mean(),
            })
    benchmark_summary = pd.DataFrame(benchmark_rows)
    account_returns = {}
    for book, label in BOOKS.items():
        path = source_root / "results" / "original_weight" / f"{book}_100_[1]" / "income" / "income_2011.pkl"
        if not path.is_file():
            raise FileNotFoundError(f"missing CTA book {label}: {path}")
        frame = pd.read_pickle(path).loc[WARMUP_START:END]
        C.assert_no_holdout_dates(frame.index[frame.index <= RESEARCH_END], f"{label} 研究期 CTA 收益")
        C.assert_oos_dates(frame.index[frame.index >= OOS_START], f"{label} 样本外 CTA 收益")
        account_returns[book] = pd.Series(
            frame[("PORTFOLIO", "net_value")].to_numpy() - 1.0,
            index=frame.index,
            name=label,
        )

    signal_rows = []
    for period, (start, end) in PERIODS.items():
        for name, signal in member_signals.items():
            common = np.isfinite(carry) & np.isfinite(signal)
            rho, counts = rank_corr(signal.where(common), carry.where(common), 8)
            signal_rows.append({
                "period": period,
                "signal": name,
                "mean_daily_spearman": rho.loc[start:end].mean(),
                "mean_names": counts.loc[start:end].mean(),
                "days": int(rho.loc[start:end].count()),
            })
    signal_carry = pd.DataFrame(signal_rows)

    correlation_rows = []
    spanning_rows = []
    single_rows = []
    for period, (start, end) in PERIODS.items():
        for book, returns in account_returns.items():
            r = returns.loc[start:end]
            x = carry_returns.loc[start:end]
            for kind in ("CS", "TS"):
                benchmark = x[kind]
                correlation_rows.append({
                    "period": period,
                    "book": BOOKS[book],
                    "carry_portfolio": kind,
                    "daily_net_return_corr": r.corr(benchmark),
                })
                one_beta, one_se, one_r2, one_n = hac_regression(
                    r, x[[kind]], lags=HAC_LAGS
                )
                single_rows.append({
                    "period": period,
                    "book": BOOKS[book],
                    "control": kind,
                    "days": one_n,
                    "alpha_ann": one_beta[0] * C.TRADING_DAYS_PER_YEAR,
                    "alpha_se_ann": one_se[0] * C.TRADING_DAYS_PER_YEAR,
                    "alpha_t": one_beta[0] / one_se[0] if one_se[0] > 0 else np.nan,
                    "beta": one_beta[1],
                    "beta_se": one_se[1],
                    "r2": one_r2,
                })
            beta, se, r2, n = hac_regression(r, x, lags=HAC_LAGS)
            spanning_rows.append({
                "period": period,
                "book": BOOKS[book],
                "days": n,
                "book_ann": r.mean() * C.TRADING_DAYS_PER_YEAR,
                "alpha_ann": beta[0] * C.TRADING_DAYS_PER_YEAR,
                "alpha_se_ann": se[0] * C.TRADING_DAYS_PER_YEAR,
                "alpha_t": beta[0] / se[0] if se[0] > 0 else np.nan,
                "beta_cs": beta[1],
                "beta_cs_se": se[1],
                "beta_ts": beta[2],
                "beta_ts_se": se[2],
                "r2": r2,
            })
    correlations = pd.DataFrame(correlation_rows)
    spanning = pd.DataFrame(spanning_rows)
    single = pd.DataFrame(single_rows)

    label = forward_sum(open_return, HORIZON)
    exit_date = pd.Series(dates, index=dates).shift(-(HORIZON + 1))
    incremental_rows, daily_ic_rows = [], []
    for period, (start, end) in PERIODS.items():
        period_label = label.where(exit_date.le(end), axis=0)
        for name, signal in member_signals.items():
            common = np.isfinite(signal) & np.isfinite(carry) & np.isfinite(period_label)
            raw, resid_ic = member_signal_ics(signal, carry, period_label)
            raw = raw.loc[start:end]
            resid_ic = resid_ic.loc[start:end]
            stats = mean_inference(resid_ic, HAC_LAGS)
            incremental_rows.append({
                "period": period,
                "test": "残差 IC",
                "signal": name,
                "raw_mean_ic": raw.mean(),
                "mean_residual_ic": stats["mean_ic"],
                "hac_se": stats["hac_se"],
                "hac_t": stats["hac_t"],
                "p": stats["p"],
                "days": stats["days"],
                "avg_names": int((common.loc[start:end].sum(axis=1)).mean()),
            })
            daily_ic_rows.append(pd.DataFrame({
                "date": dates[(dates >= start) & (dates <= end)],
                "period": period,
                "signal": name,
                "raw_ic": raw.to_numpy(),
                "residual_ic": resid_ic.to_numpy(),
            }))
    incremental = pd.DataFrame(incremental_rows)
    incremental["bh_q"] = incremental.groupby("period", group_keys=False)["p"].transform(fixed_bh)
    daily_ic = pd.concat(daily_ic_rows, ignore_index=True)

    sensitivity_rows = []
    for (period, signal), group in daily_ic.groupby(["period", "signal"]):
        for lag in (10, 20, 60):
            stats = mean_inference(group.set_index("date")["residual_ic"], lag)
            sensitivity_rows.append({
                "period": period,
                "test": "残差 IC",
                "signal": signal,
                "hac_lags": lag,
                **stats,
            })
    sensitivity = pd.DataFrame(sensitivity_rows)
    sensitivity["bh_q"] = sensitivity.groupby(
        ["period", "hac_lags"], group_keys=False
    )["p"].transform(fixed_bh)

    coverage = pd.DataFrame({
        "date": dates,
        "eligible_names": eligible.sum(axis=1).to_numpy(),
        "carry_names": active.notna().sum(axis=1).reindex(dates).to_numpy(),
    })
    coverage = coverage.loc[coverage.date.between(START, END)]
    coverage["coverage"] = coverage["carry_names"].div(coverage["eligible_names"].replace(0, np.nan))
    yearly_coverage = coverage.groupby(coverage.date.dt.year).agg(
        avg_eligible_names=("eligible_names", "mean"),
        avg_carry_names=("carry_names", "mean"),
        avg_coverage=("coverage", "mean"),
        days=("date", "size"),
    ).reset_index(names="year")

    output.mkdir(parents=True, exist_ok=True)
    signal_carry.to_csv(output / "carry_signal_corr.csv", index=False)
    correlations.to_csv(output / "carry_return_corr.csv", index=False)
    benchmark_summary.to_csv(output / "carry_benchmark_summary.csv", index=False)
    spanning.to_csv(output / "carry_spanning.csv", index=False)
    single.to_csv(output / "carry_single_factor.csv", index=False)
    incremental.to_csv(output / "carry_incremental.csv", index=False)
    incremental.assign(family="carry_residual_ic").to_csv(
        output / "full_carry_tests.csv", index=False
    )
    daily_ic.to_csv(output / "carry_daily_ic.csv", index=False)
    sensitivity.to_csv(output / "full_carry_hac_sensitivity.csv", index=False)
    carry_returns.loc[START:END].to_csv(output / "carry_daily_returns.csv", index_label="date")
    yearly_coverage.to_csv(output / "carry_coverage.csv", index=False)
    (output / "carry_definition.json").write_text(
        json.dumps({
            "source": "backtest_cta_pack original_weight income_2011.pkl and data/member_daily_input.pkl",
            "carry_cache": "data/research/daily/roll_yield/{symbol}_main_sub.pkl",
            "factor": "vendor annualized_yield for type=main_sub; no interpolation or forward fill",
            "sign": "positive when near/main settlement exceeds deferred/sub settlement (backwardation)",
            "periods": {
                period: [start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")]
                for period, (start, end) in PERIODS.items()
            },
            "warmup_start": str(WARMUP_START.date()),
            "portfolio": "same 10-day overlapping cohorts, target multiplier 2, 20% name cap and 0.00025 turnover fee as CTA momentum diagnostics; no separate slippage model",
            "return_regression": "CTA portfolio net daily returns on fixed CS and TS carry portfolio daily net returns; Newey-West 10 lags",
            "member_signals": "frozen STICKY_PERSIST_IDENTITY and STICKY_FLOW5 from runs/strategies/cta_member/research_inputs.npz",
            "residual_ic": "daily cross-sectional rank residual of member signal on carry rank; BH over 2 predeclared member signals",
            "forward_label": "sum of the next 10 valid same-contract open-to-open returns; missing legs drop the pair",
            "oos_protocol": "corrected member-signal analysis is descriptive because OOS had already been read in the prior misdirected analysis; no strategy rules are changed",
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    _plot(output, signal_carry, correlations, spanning, single, incremental)


def _plot(output, signal_carry, correlations, spanning, single, incremental):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DengXian", "Microsoft YaHei", "SimHei"],
        "axes.unicode_minus": False,
    })
    colors = {"2011–2021": "#2f7bbf", "2022–2025": "#c8692c", "2011–2025": "#3d9a6e"}
    labels = {"2011–2021": "研究期", "2022–2025": "样本外", "2011–2025": "全期"}
    periods = list(PERIODS)
    book_labels = ["主策略", "持久身份", "时序策略"]

    full_corr = correlations[correlations.period.eq("2011–2025")]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    positions = np.arange(len(MEMBER_SIGNALS))
    width = 0.24
    for i, period in enumerate(periods):
        rows = signal_carry[signal_carry.period.eq(period)].set_index("signal")
        values = rows.loc[list(MEMBER_SIGNALS), "mean_daily_spearman"]
        axes[0].bar(
            positions + (i - 1) * width, values, width=width,
            label=labels[period], color=colors[period],
        )
    axes[0].axhline(0, color="#263746", lw=0.8)
    axes[0].set_xticks(positions, list(MEMBER_SIGNALS))
    axes[0].set_title("会员持仓信号与 Carry 的秩相关")
    axes[0].set_xlabel("会员持仓信号")
    axes[0].set_ylabel("日均截面 Spearman")
    axes[0].legend(frameon=False)
    corr_matrix = full_corr.pivot(index="book", columns="carry_portfolio", values="daily_net_return_corr")
    corr_matrix = corr_matrix.reindex(list(BOOKS.values()))
    x = np.arange(len(corr_matrix))
    axes[1].bar(x - 0.18, corr_matrix["CS"], width=0.36, label="截面 carry", color="#3f7cac")
    axes[1].bar(x + 0.18, corr_matrix["TS"], width=0.36, label="时序 carry", color="#ca7444")
    axes[1].set_xticks(x, book_labels, rotation=15)
    axes[1].axhline(0, color="#263746", lw=0.8)
    axes[1].set_title("策略与 Carry 组合收益相关（全期）")
    axes[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output / "carry_corr.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2), sharey=True)
    for ax, (book, book_label) in zip(axes, zip(BOOKS, book_labels)):
        rows = spanning[spanning.book.eq(BOOKS[book])].set_index("period")
        for i, period in enumerate(periods):
            row = rows.loc[period]
            for dx, value, color in (
                (-0.18, row.book_ann * 100, "#d5dde3"),
                (0.18, row.alpha_ann * 100, colors[period]),
            ):
                ax.bar(i + dx, value, width=0.34, color=color)
                ax.text(i + dx, value, f"{value:.1f}", ha="center",
                        va="bottom" if value >= 0 else "top", fontsize=9)
        ax.axhline(0, color="#263746", lw=0.8)
        ax.set_xticks(range(len(periods)), [labels[p] for p in periods], rotation=12)
        ax.set_title(book_label)
        ax.grid(axis="y", color="#e6ebef")
        ax.set_axisbelow(True)
    axes[0].set_ylabel("算术年化收益（%）")
    fig.suptitle("控制截面与时序 carry 后的策略收益", y=1.02)
    fig.text(
        0.5, 0.94,
        "灰柱：策略本身；彩柱：carry 控制后 alpha（蓝：研究期，橙：样本外，绿：全期）",
        ha="center", fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(output / "carry_decomposition.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    panels = [
        ("persist_identity_flow_veto", "CS", "主策略的截面 carry β"),
        ("persist_identity_flow_veto", "TS", "主策略的时序 carry β"),
        ("ts_id_breadth_active_10d", "TS", "时序策略的时序 carry β"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
    for ax, (book, control, title) in zip(axes, panels):
        joint = spanning[spanning.book.eq(BOOKS[book])].set_index("period")
        one = single[
            single.book.eq(BOOKS[book]) & single.control.eq(control)
        ].set_index("period")
        for i, period in enumerate(periods):
            ax.errorbar(i - 0.12, one.loc[period, "beta"],
                        yerr=1.96 * one.loc[period, "beta_se"], fmt="o",
                        markerfacecolor="white", markeredgecolor=colors[period],
                        ecolor=colors[period], capsize=3)
            beta_key = "beta_cs" if control == "CS" else "beta_ts"
            se_key = beta_key + "_se"
            ax.errorbar(i + 0.12, joint.loc[period, beta_key],
                        yerr=1.96 * joint.loc[period, se_key], fmt="o",
                        color=colors[period], ecolor=colors[period], capsize=3)
        ax.axhline(0, color="#263746", lw=0.8)
        ax.set_xticks(range(len(periods)), [labels[p] for p in periods], rotation=12)
        ax.set_title(title)
        ax.grid(axis="y", color="#e6ebef")
        ax.set_axisbelow(True)
    axes[0].set_ylabel("回归 β（竖线为 95% 区间）")
    fig.legend(
        [
            Line2D([], [], marker="o", markerfacecolor="white", markeredgecolor="#5b6a76",
                   color="#5b6a76", linestyle="none"),
            Line2D([], [], marker="o", color="#5b6a76", linestyle="none"),
        ],
        ["仅放该 carry 组合", "截面、时序 carry 一起放"],
        loc="upper center", bbox_to_anchor=(0.5, 0.98), ncol=2, frameon=False,
    )
    fig.suptitle("Carry β：单独回归与联合回归", y=1.08)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(output / "carry_regression.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharex=True, sharey=True)
    for ax, period in zip(axes, periods):
        rows = incremental[incremental.period.eq(period)].set_index("signal").loc[list(MEMBER_SIGNALS)]
        for y, (_, row) in enumerate(rows.iterrows()):
            significant = row.bh_q < 0.05
            ax.plot([row.raw_mean_ic, row.mean_residual_ic], [y, y], color="#9aaab5", lw=1.5)
            ax.scatter(row.raw_mean_ic, y, s=60, color="#9aaab5", marker="|", linewidth=1.5)
            ax.scatter(row.mean_residual_ic, y, s=75,
                       color="#3f7cac" if significant else "white",
                       edgecolor="#3f7cac", linewidth=1.5)
        ax.set_yticks(range(len(MEMBER_SIGNALS)), list(MEMBER_SIGNALS))
        ax.set_title(labels[period])
        ax.axvline(0, color="#263746", lw=0.8)
        ax.grid(axis="x", color="#e6ebef")
        ax.set_axisbelow(True)
    axes[0].set_ylabel("会员持仓信号")
    axes[1].set_xlabel("10 日 IC")
    fig.suptitle("控制 Carry 前后的会员持仓预测信息", y=1.02)
    fig.tight_layout()
    fig.savefig(output / "carry_incremental.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default_source = Path(__file__).resolve().parents[3] / "backtest_cta_pack"
    parser.add_argument("--source-root", type=Path, default=default_source)
    parser.add_argument("--output", type=Path, default=C.study_dir("member_carry"))
    args = parser.parse_args()
    fit(args.source_root, args.output)


if __name__ == "__main__":
    main()
