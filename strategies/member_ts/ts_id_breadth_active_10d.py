"""极简纯会员时序 1A（活跃归一）：身份分位 × 广度同号确认，在活跃信号间归一至 2x，10 日分批。"""
import pandas as pd

from strategies import Targets
from strategies.member_ts.common import build_minimal_ts_targets

STRATEGY_ID = "ts_id_breadth_active_10d"
MAIN_BOOK = "TS_ID_BREADTH_ACTIVE_10D"
LABEL = "极简1A · 身份+广度(满额)"
EQUITY_CURVE_FILE = "equity_curves.csv"
HOLDING_DAYS = 10
DIRECTIONAL = True
RESEARCH_PROTOCOL = {
    "declared": "2026-12-03, active-normalized pure-TS Rule 1A (zero thresholds/caps/deadband); research only",
    "rule": "EB_ID_BREADTH * (1/RV20) normalized by active gross sum |s/RV20|, 10d overlapping cohorts, "
            "target multiplier 2.0, unified 20% equity name cap.",
    "window": "2011-01-04..2021-12-31 with 2010 warm-up; no OOS access.",
}
OOS_PROTOCOL = {
    "declared": "2026-12-03, frozen pre-OOS evaluation protocol prior to any 2022-2025 TS_ID_BREADTH_ACTIVE_10D run",
    "strategy_id": STRATEGY_ID,
    "main_book": MAIN_BOOK,
    "rule": "EB_ID_BREADTH = TS_IDENTITY (500d trailing percentile in [-1, 1] on STICKY_PERSIST_IDENTITY) "
            "when same sign as raw sticky_flow_breadth else 0; weights = (signal / RV20) / sum(|signal / RV20|), "
            "10d overlapping cohorts, target multiplier 2.0, unified 20% equity name cap, 50% margin cap, "
            "1-tick slippage primary (2-tick sensitivity).",
    "window": "research=2011-01-04..2021-12-31 (2010 warmup), oos=2022-01-04..2025-12-31, "
              "continuous=2011-01-04..2025-12-31.",
    "primary_hypothesis": "Two-sided 20-lag Newey-West HAC t-test of daily OOS (2022-2025) 1-tick net return "
                          "spread (TS_ID_BREADTH_ACTIVE_10D minus LONG_ONLY_BMK), alpha = 0.05.",
    "multiplicity_caveats": (
        "1) Selected from 4 minimal pure-TS candidates evaluated on 2011-2021 research "
        "(TS_ID_BREADTH_10D, TS_ID_BREADTH_ACTIVE_10D, TS_TREND_BREADTH_10D, TS_TREND_BREADTH_ACTIVE_10D), "
        "informed by research-only TS CTA stability diagnostics. "
        "2) Prior retired TS prototypes (TS_HYST_VETO and TS_FLOW_CTA_10D) accessed 2022-2025 OOS on the same "
        "STICKY_PERSIST_IDENTITY / sticky_flow_breadth member-rank family before simplification."
    ),
    "no_revision": "No signal, universe, volatility scaling, normalization, holding period, multiplier, or cap "
                   "changes permitted after viewing 2022-2025 OOS results.",
}


def build_targets(panel: pd.DataFrame, _bars: pd.DataFrame, start: pd.Timestamp,
                  partition: str, jobs: int) -> Targets:
    return build_minimal_ts_targets(
        panel, start, partition, jobs, mode="id_breadth", holding_days=HOLDING_DAYS, active_only=True,
    )
