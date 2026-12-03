"""当前策略定义。回测账户在 backtest，因子计算在 research。"""

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class Targets:
    weights: pd.DataFrame
    dominant: pd.DataFrame
    selection: pd.DataFrame | None = None
