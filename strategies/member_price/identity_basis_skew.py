"""BASIS_MOM_242、NEG_SKEW_242 与 STICKY_PERSIST_IDENTITY 等权百分位排名，持有天数见 HOLDING_DAYS。

规则与 sticky_basis_skew 相同，只把粘性净多占比换成持久身份（用户 2026-12-21 指定的新规格）。
"""
import numpy as np
import pandas as pd

from research.factors.member import load_extension_inputs
from research.factors.price import load_price_factors
from strategies import Targets
from strategies.common import hold_cohorts, tail_weights
from strategies.member.persist_identity import FACTOR
from strategies.member_price.sticky_basis_skew import composite_score

# 非 10 日的结果写入策略目录下 holding_<天数>/，不覆盖默认结果。
HOLDING_DAYS = 10

STRATEGY_ID = "identity_basis_skew"
MAIN_BOOK = "IDENTITY_BASIS_SKEW"
LABEL = "持久身份 + 基差动量 + 负偏度"

RANKED_FACTORS = ("BASIS_MOM_242", "NEG_SKEW_242", FACTOR)


def load_factors(panel: pd.DataFrame, start: pd.Timestamp, partition: str, jobs: int):
    """三个排名因子、候选池与主力映射；候选池要求三因子均有效。"""
    signals, dominant = load_extension_inputs(panel, start, jobs, partition=partition, names=(FACTOR,))
    identity = signals[FACTOR]
    if len(identity.columns) < 10:
        raise RuntimeError("评价区间没有足够的流动性品种及会员排名")
    basis, neg_skew = load_price_factors(identity.index, identity.columns, partition=partition, panel=panel)
    factors = dict(zip(RANKED_FACTORS, (basis, neg_skew, identity)))
    factors = {name: frame.replace([np.inf, -np.inf], np.nan) for name, frame in factors.items()}
    candidates = pd.DataFrame(True, index=identity.index, columns=identity.columns)
    for frame in factors.values():
        candidates &= frame.notna()
    return factors, candidates, dominant


def selection_summary(fresh: pd.DataFrame, score: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame([{
        "days": len(fresh),
        "trading_days_with_book": int(fresh.abs().sum(axis=1).gt(0).sum()),
        "candidates_per_day": score.notna().sum(axis=1).mean(),
        "long_slots_per_day": fresh.gt(0).sum(axis=1).mean(),
        "short_slots_per_day": fresh.lt(0).sum(axis=1).mean(),
        "fresh_gross_per_day": fresh.abs().sum(axis=1).mean(),
    }])


def build_targets(panel: pd.DataFrame, _bars: pd.DataFrame, start: pd.Timestamp,
                  partition: str, jobs: int) -> Targets:
    """在流动性池及三因子均有效的品种内构建等权截面排序目标。"""
    factors, candidates, dominant = load_factors(panel, start, partition, jobs)
    score = composite_score(factors, candidates, RANKED_FACTORS)
    fresh = tail_weights(score)
    return Targets(hold_cohorts(fresh, HOLDING_DAYS), dominant, selection=selection_summary(fresh, score))
