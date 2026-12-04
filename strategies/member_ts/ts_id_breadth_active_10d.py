"""对持久身份分位做广度同号确认，按 1/RV20 缩放并在活跃信号间归一，分批持有 10 日。"""
import numpy as np
import pandas as pd

from src import config as C
from research.factors.member import breadth_confirmed, load_member_history, trailing_percentile_signal
from strategies import Targets
from strategies.common import hold_cohorts

STRATEGY_ID = "ts_id_breadth_active_10d"
MAIN_BOOK = "TS_ID_BREADTH_ACTIVE_10D"
LABEL = "持久身份分位 + 广度确认"
HOLDING_DAYS = 10
DIRECTIONAL = True

def build_targets(panel: pd.DataFrame, _bars: pd.DataFrame, start: pd.Timestamp,
                  partition: str, jobs: int) -> Targets:
    raw, dominant, eligible = load_member_history(
        panel, start, jobs, partition, ("STICKY_PERSIST_IDENTITY", "STICKY_FLOW_BREADTH"))
    signal = breadth_confirmed(trailing_percentile_signal(raw["STICKY_PERSIST_IDENTITY"]),
                               raw["STICKY_FLOW_BREADTH"])
    ret1 = panel.pivot(index="date", columns="symbol", values="ret1").reindex_like(eligible)
    return signal_targets(signal, ret1, eligible, dominant, start, partition=partition)


def signal_targets(signal: pd.DataFrame, ret1: pd.DataFrame, eligible: pd.DataFrame, dominant: pd.DataFrame,
                   start: pd.Timestamp, *, holding_days: int = HOLDING_DAYS,
                   partition: str = "research") -> Targets:
    """信号乘以 1/RV20（下限 0.5%），在当日活跃品种间按总名义归一，再分批持有。"""
    if partition == "research":
        C.assert_no_holdout_dates(signal.index, "时序策略信号")
    elif partition not in ("oos", "combined"):
        raise ValueError(f"未知分区 {partition}")
    vol = ret1.reindex_like(signal).rolling(20, min_periods=20).std().clip(lower=0.005)
    common = eligible.reindex_like(signal).fillna(False) & np.isfinite(signal) & np.isfinite(vol)
    weighted = (signal.clip(-1.0, 1.0) / vol).where(common, 0.0).fillna(0.0)
    fresh = weighted.div(weighted.abs().sum(axis=1).replace(0.0, np.nan), axis=0).fillna(0.0)
    held = hold_cohorts(fresh, holding_days).loc[start:]
    if partition == "oos":
        C.assert_oos_dates(held.index, "时序策略目标")
    on_held = held.reindex(common.index)
    selection = pd.DataFrame({
        "candidates": common.sum(axis=1),
        "long_slots": on_held.gt(0).sum(axis=1),
        "short_slots": on_held.lt(0).sum(axis=1),
        "net_unit_weight": on_held.sum(axis=1),
        "gross_unit_weight": on_held.abs().sum(axis=1),
    }).loc[start:].rename_axis("date").reset_index()
    return Targets(held, dominant, selection)
