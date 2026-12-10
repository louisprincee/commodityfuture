"""固定动量对照组；只用于会员持仓诊断，不注册为现役策略。"""
import numpy as np
import pandas as pd
from strategies.common import hold_cohorts, tail_weights, equal_leg_weights


def momentum_weights(score: pd.DataFrame, close_return: pd.DataFrame,
                     eligible: pd.DataFrame, *, kind: str) -> pd.DataFrame:
    score = score.where(eligible & np.isfinite(score))
    if kind == 'CS':
        fresh = tail_weights(score)
    elif kind == 'TS':
        vol = close_return.rolling(20, min_periods=20).std().clip(lower=.005)
        raw = (np.sign(score) / vol).fillna(0)
        fresh = raw.div(raw.abs().sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    else:
        raise ValueError('kind must be CS or TS')
    held = (2 * hold_cohorts(fresh, 10)).clip(-.2, .2)
    if kind == 'CS':
        long, short = held.clip(lower=0), held.clip(upper=0)
        budget = np.minimum(long.sum(axis=1), -short.sum(axis=1))
        held = long.mul(budget.div(long.sum(axis=1).replace(0, np.nan)).fillna(0), axis=0)
        held += short.mul(budget.div(-short.sum(axis=1).replace(0, np.nan)).fillna(0), axis=0)
    held.loc[held.index < pd.Timestamp('2011-01-04')] = 0
    return held.shift(1).fillna(0)


def member_diagnostic_weights(identity, flow, ts_identity, breadth, close_return,
                              eligible, *, book, tail=.1, holding=10, veto=.2):
    """重建报告中的既定参数网格；不改变注册策略的默认值。"""
    if book == 'ts_id_breadth_active_10d':
        score=ts_identity.where(eligible & np.isfinite(ts_identity))
        confirmed=score.where((score*breadth).gt(0),0).where(score.notna() & breadth.notna())
        vol=close_return.rolling(20,min_periods=20).std().clip(lower=.005)
        raw=(confirmed/vol).fillna(0)
        fresh=raw.div(raw.abs().sum(axis=1).replace(0,np.nan),axis=0).fillna(0)
    else:
        score=identity.where(eligible & np.isfinite(identity))
        fresh=tail_weights(score,tail)
        if book == 'persist_identity_flow_veto':
            usable=flow.where(score.notna() & np.isfinite(flow))
            pct=usable.rank(axis=1,pct=True).where(usable.notna().sum(axis=1).ge(8),axis=0)
            fresh=equal_leg_weights(fresh.gt(0)&~pct.le(veto),fresh.lt(0)&~pct.ge(1-veto))
        elif book != 'persist_identity':
            raise ValueError('unsupported diagnostic book')
    held=(2*hold_cohorts(fresh,holding)).clip(-.2,.2)
    if book != 'ts_id_breadth_active_10d':
        long,short=held.clip(lower=0),held.clip(upper=0)
        budget=np.minimum(long.sum(axis=1),-short.sum(axis=1))
        held=long.mul(budget.div(long.sum(axis=1).replace(0,np.nan)).fillna(0),axis=0)
        held+=short.mul(budget.div(-short.sum(axis=1).replace(0,np.nan)).fillna(0),axis=0)
    held.loc[held.index<pd.Timestamp('2011-01-04')]=0
    return held.shift(1).fillna(0)
