"""2026-12-03 声明的研究期时序 CTA 层级拆分与逐年稳定性诊断。

严格限于研究期（2011–2021，2010 预热），不读取样本外数据，不构建账户持仓、整数手数或回测，
亦不导入 strategies/ 或 backtest/。输出包含完整预声明检验族（full_*.csv）与各层逐年对比诊断。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src import config as C
from src import data as D
from research.factors.member import (
    TS_FLOW_ACCEL_FAST, TS_FLOW_ACCEL_SLOW, TS_MIN_HISTORY, TS_WINDOW,
    extension_factors, market_inputs, member_tables, sticky_flow_breadth,
    timeseries_flow_experiment_factors, trailing_percentile_signal,
)
from research.ic.statistics import fixed_bh, mean_inference
from research.ic.study import forward_returns, return_matrix
from research.member.extensions import timeseries_summary
from research.member.review import (
    _FONTS, _GRID, _INK, _MUTED, _SURFACE, END, HORIZONS, MIN_DAYS, MIN_NAMES, PERIODS, START,
    evaluate_factors,
)

OUT = C.study_dir("member_timeseries") / "cta_stability"
SIGNAL_NAMES = ("L0_ID_SYM", "L1_FLOW_PULSE", "L2_ASYM_ID_GATE", "L3_CARRY_REGIME")
META = {name: {"family": "cta_stability", "sign": 1} for name in SIGNAL_NAMES}
WEIGHT_LAYERS = (
    "W0_ID_SYM_H10",
    "W1_FLOW_PULSE_H5",
    "W2_ASYM_ID_GATE_H5",
    "W3_CARRY_REGIME_H5",
    "W4_BETA_CAPPED_H5",
    "W5_BETA_CAP_BUF_H5",
)

SYMBOL_CAP = 0.15
SECTOR_CAP = 0.35
NET_EXPOSURE_CAP = 0.35
DEADBAND_REL = 0.25
COHORT_FLOW = 5
COHORT_ID = 10

PROTOCOL = {
    "declared": "2026-12-03, before computing layer-by-layer stability outputs",
    "window": f"{START}..{END}; 2010 warm-up; research partition only; no OOS access",
    "universe": "shared member universe (src.data.member_universe); common finite mask on TS_IDENTITY, "
                "raw STICKY_PERSIST_IDENTITY, TS_FLOW_ACCEL, TS_FLOW_BREADTH, and RV20",
    "signal_layers": {
        "L0_ID_SYM": f"TS_IDENTITY ({TS_WINDOW}d trailing percentile mapped to [-1, 1]).",
        "L1_FLOW_PULSE": f"Mean of TS_FLOW_ACCEL ({TS_FLOW_ACCEL_FAST}d-{TS_FLOW_ACCEL_SLOW}d) and "
                         f"TS_FLOW_BREADTH when both agree in sign, else 0.",
        "L2_ASYM_ID_GATE": "L1_FLOW_PULSE gated asymmetrically by TS_IDENTITY and raw STICKY_PERSIST_IDENTITY: "
                           "longs require TS_IDENTITY > -0.60 (1.0x if raw_identity > 0 else 0.5x); "
                           "shorts require TS_IDENTITY < 0 and raw_identity < 0.",
        "L3_CARRY_REGIME": "L2_ASYM_ID_GATE scaled to 0.5x when roll_yield_ann is finite and opposite in sign; "
                           "1.0x when aligned or missing.",
    },
    "descriptive_weight_layers": {
        "note": "Normalized unit-gross (sum |w| = 1) descriptive open-to-open return proxy for year-by-year "
                "stability diagnostics only; not a trading account or backtest.",
        "W0_ID_SYM_H10": f"Equal-gross across active L0_ID_SYM names, {COHORT_ID}d overlapping mean.",
        "W1_FLOW_PULSE_H5": f"L1_FLOW_PULSE / RV20, gross=1, {COHORT_FLOW}d overlapping mean.",
        "W2_ASYM_ID_GATE_H5": f"L2_ASYM_ID_GATE / RV20, gross=1, {COHORT_FLOW}d overlapping mean.",
        "W3_CARRY_REGIME_H5": f"L3_CARRY_REGIME / RV20, gross=1, {COHORT_FLOW}d overlapping mean.",
        "W4_BETA_CAPPED_H5": f"W3 inverse-vol with symbol cap {SYMBOL_CAP}, sector cap {SECTOR_CAP}, "
                             f"and soft net-exposure cap {NET_EXPOSURE_CAP}, then {COHORT_FLOW}d mean.",
        "W5_BETA_CAP_BUF_H5": f"W4 with {DEADBAND_REL:.0%} relative deadband rebalance buffer "
                              "(re-normalized to unit gross when nonzero).",
    },
    "ic_primary": "L0_ID_SYM, L1_FLOW_PULSE, L2_ASYM_ID_GATE, L3_CARRY_REGIME full-period h10 cross-sectional IC, "
                  "BH within the 4.",
    "ic_full": "4 signals x 4 horizons x 3 periods cross-sectional + per-symbol time-series IC, BH within the family.",
    "pure_lower_turnover": {
        "declared": "2026-12-03, after removing Carry per user instruction; evaluates pure-member CTA turnover "
                    "variants matching cross-sectional 2x equity symbol cap (0.10 unit-gross = 0.20 at 2x).",
        "variants": {
            "P0_H5_BUF0": "L2_ASYM_ID_GATE / RV20 with symbol<=0.10, sector<=0.35, |net|<=0.35, 5d cohort.",
            "P1_H5_BUF35": "P0_H5_BUF0 + 35% relative deadband buffer.",
            "P2_H10_BUF0": "L2_ASYM_ID_GATE / RV20 with symbol<=0.10, sector<=0.35, |net|<=0.35, 10d cohort.",
            "P3_H10_BUF25": "P2_H10_BUF0 + 25% relative deadband buffer.",
            "P4_H10_BUF35": "P2_H10_BUF0 + 35% relative deadband buffer.",
            "P5_H10_CORE20_BUF25": "L2_ASYM_ID_GATE requiring |L1_FLOW_PULSE| >= 0.20, 10d cohort + 25% buffer.",
        },
    },
    "exploratory": True,
}


def compute_signal_layers(
    raw_identity: pd.DataFrame,
    ts_identity: pd.DataFrame,
    ts_accel: pd.DataFrame,
    ts_breadth: pd.DataFrame,
    roll_yield: pd.DataFrame,
    ret1: pd.DataFrame,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, pd.DataFrame]:
    """Compute the 4 signal layers on the common known-at-close mask."""
    for name, frame in (("ts_identity", ts_identity), ("ts_accel", ts_accel), ("ts_breadth", ts_breadth)):
        C.assert_no_holdout_dates(frame.index, f"CTA稳定诊断输入:{name}")

    raw_identity = raw_identity.reindex_like(ts_identity)
    ts_accel = ts_accel.reindex_like(ts_identity)
    ts_breadth = ts_breadth.reindex_like(ts_identity)
    roll_yield = roll_yield.reindex_like(ts_identity)
    vol = ret1.reindex_like(ts_identity).rolling(20, min_periods=20).std().clip(lower=0.005)

    common = (
        np.isfinite(ts_identity)
        & np.isfinite(raw_identity)
        & np.isfinite(ts_accel)
        & np.isfinite(ts_breadth)
        & np.isfinite(vol)
    )

    agree = (ts_accel * ts_breadth).gt(0)
    l1 = (0.5 * (ts_accel + ts_breadth)).where(agree, 0.0)

    long_scale = pd.DataFrame(
        np.where(raw_identity.gt(0), 1.0, 0.5),
        index=ts_identity.index,
        columns=ts_identity.columns,
    ).where(ts_identity.gt(-0.60), 0.0)
    short_ok = ts_identity.lt(0.0) & raw_identity.lt(0.0)
    l2 = pd.DataFrame(0.0, index=ts_identity.index, columns=ts_identity.columns)
    l2 = l2.where(~l1.gt(0), l1 * long_scale)
    l2 = l2.where(~(l1.lt(0) & short_ok), l1)

    ry_opposite = roll_yield.notna() & (l2 * roll_yield).lt(0)
    l3 = l2.where(~ry_opposite, 0.5 * l2)

    layers = {
        "L0_ID_SYM": ts_identity.where(common),
        "L1_FLOW_PULSE": l1.where(common),
        "L2_ASYM_ID_GATE": l2.where(common),
        "L3_CARRY_REGIME": l3.where(common),
    }
    return layers, common, vol


def _normalize_gross(row: np.ndarray) -> np.ndarray:
    gross = float(np.abs(row).sum())
    return row / gross if gross > 0.0 else np.zeros_like(row)


def apply_risk_caps_row(
    weights: np.ndarray,
    sectors: list[str],
    symbol_cap: float = SYMBOL_CAP,
    sector_cap: float = SECTOR_CAP,
    net_cap: float = NET_EXPOSURE_CAP,
    fill_gross: bool = False,
) -> np.ndarray:
    """Apply symbol, sector, and net-exposure caps without re-inflating above any cap."""
    w = np.nan_to_num(weights.astype(float), nan=0.0)
    w = _normalize_gross(w)
    if not np.any(w):
        return w

    sec_arr = np.asarray(sectors)
    unique_secs = tuple(dict.fromkeys(sectors))
    sec_masks = [sec_arr == sec for sec in unique_secs]

    w = np.clip(w, -symbol_cap, symbol_cap)
    for mask in sec_masks:
        sec_gross = float(np.abs(w[mask]).sum())
        if sec_gross > sector_cap:
            w[mask] *= sector_cap / sec_gross

    net = float(w.sum())
    if abs(net) > net_cap:
        pos = w > 0
        neg = w < 0
        pos_sum = float(w[pos].sum())
        neg_sum = float(-w[neg].sum())
        if net > net_cap and pos_sum > 0.0:
            w[pos] *= (neg_sum + net_cap) / pos_sum
        elif net < -net_cap and neg_sum > 0.0:
            w[neg] *= (pos_sum + net_cap) / neg_sum

    if not fill_gross:
        return w

    for _ in range(24):
        gross = float(np.abs(w).sum())
        rem_gross = 1.0 - gross
        if rem_gross <= 1e-9:
            break

        sec_room = np.array([max(0.0, sector_cap - float(np.abs(w[m]).sum())) for m in sec_masks])
        can_sec = np.zeros(len(w), dtype=bool)
        sym_room = np.maximum(0.0, symbol_cap - np.abs(w))
        for m, sr in zip(sec_masks, sec_room):
            if sr > 1e-12:
                can_sec[m] = True
        exp = (np.abs(w) > 1e-12) & (sym_room > 1e-12) & can_sec
        if not np.any(exp):
            break

        # Step A: proportional expansion when net room allows.
        net = float(w.sum())
        d_net = float(w[exp].sum())
        exp_gross = float(np.abs(w[exp]).sum())
        step = rem_gross / exp_gross
        step = min(step, float(np.min(sym_room[exp] / np.abs(w[exp]))))
        for m, sr in zip(sec_masks, sec_room):
            m_exp = m & exp
            if np.any(m_exp):
                step = min(step, sr / float(np.abs(w[m_exp]).sum()))
        if d_net > 1e-12:
            step = min(step, max(0.0, net_cap - net) / d_net)
        elif d_net < -1e-12:
            step = min(step, max(0.0, net + net_cap) / (-d_net))
        if step > 1e-12:
            w[exp] *= 1.0 + step
            continue

        # Step B: net-neutral balanced expansion across both legs when net cap is binding.
        pos_exp = exp & (w > 0)
        neg_exp = exp & (w < 0)
        if not (np.any(pos_exp) and np.any(neg_exp)):
            break
        pos_sum = float(w[pos_exp].sum())
        neg_sum = float(-w[neg_exp].sum())
        s_pos = float(np.min(sym_room[pos_exp] / w[pos_exp]))
        s_neg = float(np.min(sym_room[neg_exp] / (-w[neg_exp])))
        for m, sr in zip(sec_masks, sec_room):
            mp, mn = m & pos_exp, m & neg_exp
            if np.any(mp):
                s_pos = min(s_pos, sr / float(w[mp].sum()))
            if np.any(mn):
                s_neg = min(s_neg, sr / float(-w[mn].sum()))
        pair_amt = min(s_pos * pos_sum, s_neg * neg_sum, 0.5 * rem_gross)
        for m, sr in zip(sec_masks, sec_room):
            mp, mn = m & pos_exp, m & neg_exp
            if np.any(mp) and np.any(mn):
                used_per_unit = float(w[mp].sum()) / pos_sum + float(-w[mn].sum()) / neg_sum
                if used_per_unit > 1e-12:
                    pair_amt = min(pair_amt, sr / used_per_unit)
        if pair_amt <= 1e-12:
            break
        w[pos_exp] *= 1.0 + pair_amt / pos_sum
        w[neg_exp] *= 1.0 + pair_amt / neg_sum

    return w


def apply_deadband_buffer(weights: pd.DataFrame, rel_tol: float = DEADBAND_REL) -> pd.DataFrame:
    """Apply relative rebalance deadband on daily weight matrix while preserving caps and exits."""
    arr = np.nan_to_num(weights.to_numpy(dtype=float), nan=0.0)
    out = np.zeros_like(arr)
    prev = np.zeros(arr.shape[1], dtype=float)
    for t in range(arr.shape[0]):
        target = arr[t]
        denom = np.maximum(np.abs(target), np.abs(prev))
        diff = np.abs(target - prev)
        change = np.where(denom > 0, diff > rel_tol * denom, False)
        prev = np.where(change, target, prev)
        gross = float(np.abs(prev).sum())
        if gross > 1.0:
            prev = prev / gross
        out[t] = prev
    return pd.DataFrame(out, index=weights.index, columns=weights.columns)


def build_descriptive_weights(
    signals: dict[str, pd.DataFrame],
    vol: pd.DataFrame,
    sectors: dict[str, str],
) -> dict[str, pd.DataFrame]:
    """Construct the 6 progressive descriptive weight frames (sum |w| <= 1, no account simulation)."""
    def norm_rows(df: pd.DataFrame) -> pd.DataFrame:
        gross = df.abs().sum(axis=1)
        return df.div(gross.where(gross > 0), axis=0).fillna(0.0)

    def cohort_smooth(df: pd.DataFrame, days: int) -> pd.DataFrame:
        return df.rolling(days, min_periods=1).mean()

    w0 = cohort_smooth(norm_rows(signals["L0_ID_SYM"].fillna(0.0)), COHORT_ID)
    w1 = cohort_smooth(norm_rows((signals["L1_FLOW_PULSE"] / vol).fillna(0.0)), COHORT_FLOW)
    w2 = cohort_smooth(norm_rows((signals["L2_ASYM_ID_GATE"] / vol).fillna(0.0)), COHORT_FLOW)
    w3 = cohort_smooth(norm_rows((signals["L3_CARRY_REGIME"] / vol).fillna(0.0)), COHORT_FLOW)

    sec_list = [sectors.get(col, "other") for col in w3.columns]
    raw_w3 = norm_rows((signals["L3_CARRY_REGIME"] / vol).fillna(0.0))
    capped_rows = np.vstack([
        apply_risk_caps_row(raw_w3.iloc[i].to_numpy(dtype=float), sec_list)
        for i in range(len(raw_w3))
    ])
    w4 = cohort_smooth(pd.DataFrame(capped_rows, index=w3.index, columns=w3.columns), COHORT_FLOW)
    w5 = apply_deadband_buffer(w4, DEADBAND_REL)

    return {
        "W0_ID_SYM_H10": w0,
        "W1_FLOW_PULSE_H5": w1,
        "W2_ASYM_ID_GATE_H5": w2,
        "W3_CARRY_REGIME_H5": w3,
        "W4_BETA_CAPPED_H5": w4,
        "W5_BETA_CAP_BUF_H5": w5,
    }


def build_pure_lower_turnover_weights(
    signals: dict[str, pd.DataFrame],
    vol: pd.DataFrame,
    sectors: dict[str, str],
) -> dict[str, pd.DataFrame]:
    """Pure-member (no Carry) CTA variants scaled to match CS 2x symbol cap (0.10 unit-gross)."""
    def norm_rows(df: pd.DataFrame) -> pd.DataFrame:
        gross = df.abs().sum(axis=1)
        return df.div(gross.where(gross > 0), axis=0).fillna(0.0)

    def cap_frame(raw_df: pd.DataFrame) -> pd.DataFrame:
        sec_list = [sectors.get(col, "other") for col in raw_df.columns]
        capped = np.vstack([
            apply_risk_caps_row(
                raw_df.iloc[i].to_numpy(dtype=float),
                sec_list,
                symbol_cap=0.10,
                sector_cap=SECTOR_CAP,
                net_cap=NET_EXPOSURE_CAP,
            )
            for i in range(len(raw_df))
        ])
        return pd.DataFrame(capped, index=raw_df.index, columns=raw_df.columns)

    l2 = signals["L2_ASYM_ID_GATE"]
    l1 = signals["L1_FLOW_PULSE"]
    base_capped = cap_frame(norm_rows((l2 / vol).fillna(0.0)))
    core_l2 = l2.where(l1.abs().ge(0.20), 0.0)
    core_capped = cap_frame(norm_rows((core_l2 / vol).fillna(0.0)))

    h5 = base_capped.rolling(5, min_periods=1).mean()
    h10 = base_capped.rolling(10, min_periods=1).mean()
    h10_core = core_capped.rolling(10, min_periods=1).mean()

    return {
        "P0_H5_BUF0": h5,
        "P1_H5_BUF35": apply_deadband_buffer(h5, 0.35),
        "P2_H10_BUF0": h10,
        "P3_H10_BUF25": apply_deadband_buffer(h10, 0.25),
        "P4_H10_BUF35": apply_deadband_buffer(h10, 0.35),
        "P5_H10_CORE20_BUF25": apply_deadband_buffer(h10_core, 0.25),
    }


def _perf_stats(daily_ret: pd.Series, turnover: pd.Series) -> dict[str, float]:
    r = daily_ret.dropna()
    if len(r) < 20:
        return {
            "days": float(len(r)), "ann_return": np.nan, "ann_vol": np.nan, "sharpe": np.nan,
            "max_drawdown": np.nan, "hac_t": np.nan, "mean_turnover": np.nan,
            "net_1bp_ann": np.nan, "net_2bp_ann": np.nan, "net_5bp_ann": np.nan,
        }
    ann_ret = float(r.mean() * C.TRADING_DAYS_PER_YEAR)
    ann_vol = float(r.std(ddof=1) * np.sqrt(C.TRADING_DAYS_PER_YEAR))
    sharpe = ann_ret / ann_vol if ann_vol > 0 else np.nan
    cum = (1.0 + r).cumprod()
    mdd = float((cum / cum.cummax() - 1.0).min())
    hac = mean_inference(r, 20, MIN_DAYS) if len(r) >= MIN_DAYS else {"hac_t": np.nan}
    to = float(turnover.reindex(r.index).mean())
    return {
        "days": float(len(r)),
        "ann_return": ann_ret,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "max_drawdown": mdd,
        "hac_t": float(hac["hac_t"]),
        "mean_turnover": to,
        "net_1bp_ann": ann_ret - to * 1e-4 * C.TRADING_DAYS_PER_YEAR,
        "net_2bp_ann": ann_ret - to * 2e-4 * C.TRADING_DAYS_PER_YEAR,
        "net_5bp_ann": ann_ret - to * 5e-4 * C.TRADING_DAYS_PER_YEAR,
    }


def evaluate_descriptive_stability(
    weights_by_layer: dict[str, pd.DataFrame],
    fwd_open_1d: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Evaluate overall, half-period, and year-by-year descriptive return stability."""
    daily_rows = []
    summary_rows = []
    yearly_rows = []

    for layer, w in weights_by_layer.items():
        r_mat = fwd_open_1d.reindex_like(w)
        # Weight formed at close t trades at t+1 open, matching 1-day open-to-open label at row t.
        active = r_mat.notna()
        eff_w = w.where(active, 0.0)
        port_ret = (eff_w * r_mat.fillna(0.0)).sum(axis=1)
        port_ret = port_ret.loc[eff_w.abs().sum(axis=1).gt(0) | r_mat.notna().any(axis=1)]
        turnover = eff_w.diff().abs().sum(axis=1).fillna(eff_w.abs().sum(axis=1))
        net_exp = eff_w.sum(axis=1)

        daily_df = pd.DataFrame({
            "date": port_ret.index,
            "layer": layer,
            "return": port_ret.values,
            "turnover": turnover.reindex(port_ret.index).values,
            "gross": eff_w.abs().sum(axis=1).reindex(port_ret.index).values,
            "net_exposure": net_exp.reindex(port_ret.index).values,
        })
        daily_rows.append(daily_df)

        # Year-by-year breakdown
        yr_rets = []
        for year, grp in daily_df.groupby(daily_df["date"].dt.year):
            st = _perf_stats(grp.set_index("date")["return"], grp.set_index("date")["turnover"])
            yr_rets.append((int(year), st["ann_return"]))
            yearly_rows.append({"layer": layer, "year": int(year), **st})

        total_sum_ret = float(port_ret.sum())
        yr_sum = {int(y): float(g["return"].sum()) for y, g in daily_df.groupby(daily_df["date"].dt.year)}
        pos_years = sum(1 for _, v in yr_rets if v > 0)
        max_yr_sum = max(yr_sum.values()) if yr_sum else np.nan
        top1_share = (max_yr_sum / total_sum_ret) if total_sum_ret > 0 else np.nan

        for period, (left, right) in PERIODS.items():
            sub = port_ret.loc[left:right]
            sub_to = turnover.loc[left:right]
            st = _perf_stats(sub, sub_to)
            row = {"layer": layer, "period": period, **st}
            if period == "2011-2021":
                row["pos_years"] = pos_years
                row["total_years"] = len(yr_rets)
                row["top1_year_share"] = top1_share
                row["mean_abs_net_exp"] = float(net_exp.reindex(port_ret.index).abs().mean())
            else:
                row["pos_years"] = np.nan
                row["total_years"] = np.nan
                row["top1_year_share"] = np.nan
                row["mean_abs_net_exp"] = float(net_exp.loc[left:right].abs().mean())
            summary_rows.append(row)

    return pd.concat(daily_rows, ignore_index=True), pd.DataFrame(summary_rows), pd.DataFrame(yearly_rows)


def build_inputs(jobs: int):
    panel = D.load_panel()
    C.assert_no_holdout_dates(panel["date"], "CTA 稳定研究面板")
    panel = panel.loc[panel["symbol"].isin(C.COMMODITY_SYMBOLS)].sort_values(["date", "symbol"])
    eligible, dominant = D.member_universe(panel, pd.Timestamp(START), "research")

    def one(symbol):
        tables = member_tables(symbol, eligible.index, top20=True, partition="research")
        market = market_inputs(panel, symbol).reindex(eligible.index)
        ext = extension_factors(tables, market, names=("STICKY_PERSIST_IDENTITY", "STICKY_FLOW"))
        breadth = sticky_flow_breadth(tables, market)
        return ext["STICKY_PERSIST_IDENTITY"], ext["STICKY_FLOW"], breadth

    symbols = list(eligible.columns)
    parts = Parallel(n_jobs=jobs, prefer="threads")(delayed(one)(symbol) for symbol in symbols)
    raw_identity = pd.DataFrame({s: p[0] for s, p in zip(symbols, parts)}, index=eligible.index)
    flow = pd.DataFrame({s: p[1] for s, p in zip(symbols, parts)}, index=eligible.index)
    breadth = pd.DataFrame({s: p[2] for s, p in zip(symbols, parts)}, index=eligible.index)

    ts_identity = trailing_percentile_signal(raw_identity)
    flow_exp = timeseries_flow_experiment_factors(flow, breadth)
    ret1 = panel.pivot(index="date", columns="symbol", values="ret1").reindex_like(eligible)
    roll_yield = panel.pivot(index="date", columns="symbol", values="roll_yield_ann").reindex_like(eligible)

    signals, common, vol = compute_signal_layers(
        raw_identity, ts_identity, flow_exp["TS_FLOW_ACCEL"], flow_exp["TS_FLOW_BREADTH"], roll_yield, ret1
    )
    common &= eligible
    signals = {name: frame.where(common).loc[START:END] for name, frame in signals.items()}
    vol_sub = vol.where(common).loc[START:END]

    bars = D.load_contracts("research")
    returns = return_matrix(dominant, bars.set_index(["contract", "date"])["open"])
    labels = {h: forward_returns(returns, h).loc[START:END] for h in HORIZONS}
    return signals, vol_sub, labels


def plot_ablation(daily: pd.DataFrame, yearly: pd.DataFrame, out_path: Path) -> None:
    colors = {
        "W0_ID_SYM_H10": "#7f8c8d",
        "W1_FLOW_PULSE_H5": "#2980b9",
        "W2_ASYM_ID_GATE_H5": "#8e44ad",
        "W3_CARRY_REGIME_H5": "#d35400",
        "W4_BETA_CAPPED_H5": "#27ae60",
        "W5_BETA_CAP_BUF_H5": "#111111",
    }
    labels = {
        "W0_ID_SYM_H10": "L0 身份对称 (10d)",
        "W1_FLOW_PULSE_H5": "L1 流加速+广度 (5d)",
        "W2_ASYM_ID_GATE_H5": "L2 +非对称身份基线",
        "W3_CARRY_REGIME_H5": "L3 +展期结构缩放",
        "W4_BETA_CAPPED_H5": "L4 +净头寸/板块限幅",
        "W5_BETA_CAP_BUF_H5": "L5 +25%调仓死区",
    }

    with plt.rc_context({**_FONTS, "text.color": _INK, "axes.labelcolor": _MUTED}):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), facecolor=_SURFACE)
        for layer in WEIGHT_LAYERS:
            sub = daily[daily["layer"] == layer].sort_values("date")
            cum = sub["return"].cumsum() * 100.0
            lw = 2.1 if layer in ("W0_ID_SYM_H10", "W4_BETA_CAPPED_H5", "W5_BETA_CAP_BUF_H5") else 1.2
            ls = "--" if layer == "W0_ID_SYM_H10" else "-"
            ax1.plot(pd.to_datetime(sub["date"]), cum, label=labels[layer], color=colors[layer], linewidth=lw, linestyle=ls)

        ax1.axhline(0.0, color=_MUTED, linewidth=0.8)
        ax1.set_title("累计描述性收益分解（单位总名义，2011–2021）", fontsize=11, color=_INK, pad=10)
        ax1.set_ylabel("累计单利收益 (%)", color=_INK)
        ax1.grid(color=_GRID, linestyle=":", linewidth=0.7)
        ax1.legend(frameon=False, fontsize=8.5, loc="upper left")

        focus = ("W0_ID_SYM_H10", "W2_ASYM_ID_GATE_H5", "W4_BETA_CAPPED_H5", "W5_BETA_CAP_BUF_H5")
        piv = yearly[yearly["layer"].isin(focus)].pivot(index="year", columns="layer", values="ann_return") * 100.0
        x = np.arange(len(piv.index))
        width = 0.2
        for idx, layer in enumerate(focus):
            ax2.bar(x + (idx - 1.5) * width, piv[layer].values, width=width, color=colors[layer], label=labels[layer])
        ax2.axhline(0.0, color=_MUTED, linewidth=0.8)
        ax2.set_xticks(x)
        ax2.set_xticklabels([str(y) for y in piv.index], fontsize=8.5)
        ax2.set_title("逐年年化描述性收益对照 (%)", fontsize=11, color=_INK, pad=10)
        ax2.grid(axis="y", color=_GRID, linestyle=":", linewidth=0.7)
        ax2.legend(frameon=False, fontsize=8.5, loc="upper left")

        fig.tight_layout()
        fig.savefig(out_path, dpi=180)
        plt.close(fig)


def run(jobs: int = 8) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "protocol.json").write_text(json.dumps(PROTOCOL, ensure_ascii=False, indent=2))
    signals, vol, labels = build_inputs(jobs)

    summary_ic, daily_ic, ts_ic = evaluate_factors(signals, labels, META)
    summary_ic.to_csv(OUT / "full_signal_ic.csv", index=False)
    daily_ic.to_csv(OUT / "full_daily_ic.csv", index=False)

    ts_ic.to_csv(OUT / "full_timeseries_ic.csv", index=False)
    timeseries_summary(ts_ic).to_csv(OUT / "full_symbol_summary.csv", index=False)

    weights = build_descriptive_weights(signals, vol, C.SECTOR)
    daily, summary, yearly = evaluate_descriptive_stability(weights, labels[1])
    daily.to_csv(OUT / "full_descriptive_daily.csv", index=False)
    summary.to_csv(OUT / "full_stability_summary.csv", index=False)
    yearly.to_csv(OUT / "full_yearly_ablation.csv", index=False)
    plot_ablation(daily, yearly, OUT / "cta_stability_ablation.png")

    pure_weights = build_pure_lower_turnover_weights(signals, vol, C.SECTOR)
    _, pure_summary, pure_yearly = evaluate_descriptive_stability(pure_weights, labels[1])
    pure_summary.to_csv(OUT / "full_pure_turnover_summary.csv", index=False)
    pure_yearly.to_csv(OUT / "full_pure_turnover_yearly.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="研究期时序 CTA 逐年稳定性与层级拆分诊断")
    parser.add_argument("--jobs", type=int, default=8)
    run(parser.parse_args().jobs)
