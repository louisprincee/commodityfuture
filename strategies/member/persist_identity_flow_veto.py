"""沿用持久身份的两端选样，用 5 日持仓流否决开仓。缺流保留，否决后空位不补。"""
import numpy as np
import pandas as pd

from research.factors.member import load_extension_inputs
from strategies import Targets
from strategies.common import HORIZON, veto_weights, hold_cohorts
from strategies.member.persist_identity import FACTOR

GATE_FLOW = "STICKY_FLOW5"
GATE_VETO = .20

STRATEGY_ID = "persist_identity_flow_veto"
MAIN_BOOK = "PERSIST_IDENTITY_FLOW_VETO"
LABEL = "持久身份 + 持仓流否决"


def build_targets(panel: pd.DataFrame, _bars: pd.DataFrame, start: pd.Timestamp,
                  partition: str, jobs: int) -> Targets:
    signals, dominant = load_extension_inputs(panel, start, jobs, partition=partition, names=(FACTOR, GATE_FLOW))
    return _targets(signals[FACTOR], signals[GATE_FLOW], dominant, start)


def _targets(score: pd.DataFrame, flow: pd.DataFrame, dominant: pd.DataFrame, start: pd.Timestamp) -> Targets:
    fresh = veto_weights(score, flow, veto_share=GATE_VETO)
    selection = pd.DataFrame({
        "candidates": np.isfinite(score).sum(axis=1),
        "long_slots": fresh.gt(0).sum(axis=1),
        "short_slots": fresh.lt(0).sum(axis=1),
        "fresh_gross": fresh.abs().sum(axis=1),
    }).rename_axis("date").reset_index()
    return Targets(hold_cohorts(fresh, HORIZON).loc[start:], dominant, selection)
