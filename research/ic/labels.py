"""会员研究共用的收益标签：主力同合约开盘到开盘收益及其多日连乘。"""
from __future__ import annotations

from functools import reduce
from operator import mul

import numpy as np
import pandas as pd


def return_matrix(contract_map: pd.DataFrame, bar_open: pd.Series) -> pd.DataFrame:
    """交易日开盘使用前一收盘主力映射；同合约到下一开盘，缺失日不跨越。"""
    dates = contract_map.index
    ids = contract_map.shift(1).to_numpy().ravel()
    entry_date = dates.to_numpy().repeat(len(contract_map.columns))
    exit_date = dates.to_series().shift(-1).to_numpy().repeat(len(contract_map.columns))
    entry = bar_open.reindex(pd.MultiIndex.from_arrays([ids, entry_date])).to_numpy()
    exit_price = bar_open.reindex(pd.MultiIndex.from_arrays([ids, exit_date])).to_numpy()
    valid = (entry > 0) & (exit_price > 0)
    ret = np.divide(exit_price, entry, out=np.full(len(entry), np.nan), where=valid) - 1
    return pd.DataFrame(ret.reshape(contract_map.shape), index=dates, columns=contract_map.columns)


def forward_returns(returns: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """信号日之后连续 horizon 段主力开盘收益连乘，任何单日缺失则整段缺失。"""
    if horizon < 1:
        raise ValueError("累计收益窗口必须为正")
    legs = (1 + returns.shift(-(1 + offset)) for offset in range(horizon))
    return reduce(mul, legs) - 1
