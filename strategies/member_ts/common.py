"""极简纯时序 CTA 共享信号与风险平价目标构造（零门槛/零死区/零注水）。"""
from __future__ import annotations

from joblib import Parallel, delayed
import numpy as np
import pandas as pd

from src import config as C
from src import data as D
from research.factors.member import (
    TS_MIN_HISTORY,
    TS_WINDOW,
    extension_factors,
    market_inputs,
    member_tables,
    sticky_flow_breadth,
    trailing_percentile_signal,
)
from strategies import Targets
from strategies.common import hold_cohorts


def compute_minimal_pure_ts_targets(
    signal: pd.DataFrame,
    ret1: pd.DataFrame,
    eligible: pd.DataFrame,
    dominant: pd.DataFrame,
    start: pd.Timestamp,
    *,
    holding_days: int = 10,
    active_only: bool = False,
    partition: str = "research",
) -> Targets:
    """极简纯时序风险平价目标：按自身信号乘以 1/RV20；active_only 仅在非零活跃信号间归一。"""
    if partition == "research":
        C.assert_no_holdout_dates(signal.index, "极简时序策略信号")
    elif partition not in ("oos", "combined"):
        raise ValueError(f"未知分区 {partition}")
    vol = ret1.reindex_like(signal).rolling(20, min_periods=20).std().clip(lower=0.005)
    common = eligible.reindex_like(signal).fillna(False) & np.isfinite(signal) & np.isfinite(vol)

    weighted = (signal.clip(-1.0, 1.0) / vol).where(common, 0.0).fillna(0.0)
    if active_only:
        denom = weighted.abs().sum(axis=1).replace(0.0, np.nan)
    else:
        denom = (1.0 / vol).where(common, 0.0).sum(axis=1).replace(0.0, np.nan)
    fresh = weighted.div(denom, axis=0).fillna(0.0)
    held = hold_cohorts(fresh, holding_days).loc[start:]
    if partition == "oos":
        C.assert_oos_dates(held.index, "极简时序策略目标")

    selection = pd.DataFrame({
        "candidates": common.sum(axis=1),
        "long_slots": held.reindex(common.index).gt(0).sum(axis=1),
        "short_slots": held.reindex(common.index).lt(0).sum(axis=1),
        "net_unit_weight": held.reindex(common.index).sum(axis=1),
        "gross_unit_weight": held.reindex(common.index).abs().sum(axis=1),
    }).loc[start:].rename_axis("date").reset_index()
    return Targets(held, dominant, selection)


def build_minimal_ts_targets(
    panel: pd.DataFrame,
    start: pd.Timestamp,
    partition: str,
    jobs: int,
    *,
    mode: str,
    holding_days: int = 10,
    trend_days: int = 60,
    active_only: bool = False,
) -> Targets:
    """加载对应分区纯时序信号并构建极简 CTA 策略目标。"""
    if partition == "research":
        C.assert_no_holdout_dates(panel["date"], "极简时序策略日面板")
    elif partition == "oos":
        C.assert_oos_dates(panel.loc[panel["date"].ge(start), "date"], "极简时序策略日面板")
    elif partition != "combined":
        raise ValueError(f"未知分区 {partition}")
    panel = panel.loc[panel["symbol"].isin(C.COMMODITY_SYMBOLS)].sort_values(["date", "symbol"])
    eligible, dominant = D.member_universe(panel, start, partition)

    need_id = mode == "id_breadth"

    def one(symbol: str):
        tables = member_tables(symbol, eligible.index, top20=True, partition=partition)
        market = market_inputs(panel, symbol).reindex(eligible.index)
        breadth = sticky_flow_breadth(tables, market)
        if not need_id:
            return None, breadth
        ext = extension_factors(tables, market, names=("STICKY_PERSIST_IDENTITY",))
        return ext["STICKY_PERSIST_IDENTITY"], breadth

    symbols = list(eligible.columns)
    parts = Parallel(n_jobs=jobs, prefer="threads")(delayed(one)(s) for s in symbols)
    raw_breadth = pd.DataFrame({s: p[1] for s, p in zip(symbols, parts)}, index=eligible.index)
    ret1 = panel.pivot(index="date", columns="symbol", values="ret1").reindex_like(eligible)

    if mode == "id_breadth":
        raw_id = pd.DataFrame({s: p[0] for s, p in zip(symbols, parts)}, index=eligible.index)
        ts_id = trailing_percentile_signal(raw_id, window=TS_WINDOW, min_history=TS_MIN_HISTORY)
        signal = ts_id.where((ts_id * raw_breadth).gt(0), 0.0).where(
            np.isfinite(ts_id) & np.isfinite(raw_breadth)
        )
    elif mode == "trend_breadth":
        ret_n = np.expm1(np.log1p(ret1).rolling(trend_days, min_periods=trend_days).sum())
        trend_sign = np.sign(ret_n)
        signal = trend_sign.where((trend_sign * raw_breadth).gt(0), 0.0).where(
            ret_n.notna() & np.isfinite(raw_breadth)
        )
    else:
        raise ValueError(f"未知极简时序模式: {mode}")

    return compute_minimal_pure_ts_targets(
        signal, ret1, eligible, dominant, start,
        holding_days=holding_days, active_only=active_only, partition=partition,
    )
