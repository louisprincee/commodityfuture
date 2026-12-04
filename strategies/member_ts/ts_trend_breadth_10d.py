"""极简时序规则 3：60 日价格动量方向 × 粘性席位广度同号确认，等波预算 10 日分批（仅 2011–2021）。"""
import pandas as pd

from strategies import Targets
from strategies.member_ts.common import build_minimal_ts_targets

STRATEGY_ID = "ts_trend_breadth_10d"
MAIN_BOOK = "TS_TREND_BREADTH_10D"
LABEL = "极简3 · 60日动量+广度确认"
EQUITY_CURVE_FILE = "equity_curves.csv"
HOLDING_DAYS = 10
TREND_DAYS = 60
DIRECTIONAL = True
RESEARCH_PROTOCOL = {
    "declared": "2026-12-03, minimal pure-TS Rule 3 (60d price return sign confirmed by raw sticky breadth); research only",
    "rule": "sign(60d dominant return) when same sign as raw sticky breadth else 0, scaled by equal-vol budget "
            "(1/RV20 / sum(1/RV20)), 10d overlapping cohorts, target multiplier 2.0, unified 20% equity cap.",
    "window": "2011-01-04..2021-12-31 with 2010 warm-up; no OOS access.",
}


def build_targets(panel: pd.DataFrame, _bars: pd.DataFrame, start: pd.Timestamp,
                  partition: str, jobs: int) -> Targets:
    if partition != "research":
        raise ValueError("极简纯时序策略仅允许运行 2011–2021 研究期")
    return build_minimal_ts_targets(
        panel, start, partition, jobs,
        mode="trend_breadth", holding_days=HOLDING_DAYS, trend_days=TREND_DAYS,
    )
