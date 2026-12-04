"""按有效的 STICKY_PERSIST_IDENTITY 截面排序，取两端构建多空仓位。"""
import numpy as np
import pandas as pd

from research.factors.member import load_extension_inputs
from strategies import Targets
from strategies.common import HORIZON, TAIL_SHARE, hold_cohorts, tail_weights

STRATEGY_ID = "persist_identity"
MAIN_BOOK = "PERSIST_IDENTITY"
LABEL = "持久粘性身份"
FACTOR = "STICKY_PERSIST_IDENTITY"


def build_targets(panel: pd.DataFrame, _bars: pd.DataFrame, start: pd.Timestamp,
                  partition: str, jobs: int) -> Targets:
    signals, dominant = load_extension_inputs(panel, start, jobs, partition=partition, names=(FACTOR,))
    return _targets(signals[FACTOR], dominant, start)


def _targets(score: pd.DataFrame, dominant: pd.DataFrame, start: pd.Timestamp) -> Targets:
    common = np.isfinite(score)
    fresh = tail_weights(score.where(common), TAIL_SHARE)
    selection = pd.DataFrame({
        "candidates": common.sum(axis=1),
        "long_slots": fresh.gt(0).sum(axis=1),
        "short_slots": fresh.lt(0).sum(axis=1),
        "sample_hash": pd.util.hash_pandas_object(common, index=True),
        "fresh_gross": fresh.abs().sum(axis=1),
    }).rename_axis("date").reset_index()
    return Targets(hold_cohorts(fresh, HORIZON).loc[start:], dominant, selection)
