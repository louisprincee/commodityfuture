"""仅合成数据：动量诊断的收益时点、费用和 HAC 边界。"""
import numpy as np
import pandas as pd
from research.member.momentum import forward_sum,hac_regression
from strategies.momentum import momentum_weights


def test_forward_label_starts_next_open_and_requires_every_leg():
    r=pd.DataFrame({'x':[.01,.02,.03,.04,np.nan,.06]})
    y=forward_sum(r,2)
    assert np.isclose(y.x.iloc[0],.05)
    assert np.isclose(y.x.iloc[1],.07)
    assert y.x.iloc[2:].isna().all()


def test_target_cannot_use_same_day_signal_and_obeys_caps():
    dates=pd.bdate_range('2011-01-04',periods=30)
    score=pd.DataFrame(np.tile(np.arange(10),(30,1)),index=dates,dtype=float)
    returns=score*.00001+.01;eligible=score.notna()
    w=momentum_weights(score,returns,eligible,kind='CS')
    assert w.iloc[0].eq(0).all()
    assert w.iloc[1].abs().sum()>0
    assert w.abs().max().max()<=.2+1e-12
    assert np.allclose(w.sum(axis=1),0)


def test_hac_ols_recovers_coefficients_with_independent_synthetic_errors():
    rng=np.random.default_rng(110)
    x=pd.DataFrame(rng.normal(size=(600,2)),columns=['a','b'])
    noise=rng.normal(scale=.01,size=600)
    y=pd.Series(.03+.5*x.a-.2*x.b+noise)
    beta,se,r2,n=hac_regression(y,x)
    assert n==600 and r2>.99
    np.testing.assert_allclose(beta,[.03,.5,-.2],atol=.002)
    assert (se>0).all()


def test_bartlett_lag_one_matches_closed_form_alternating_errors():
    y=pd.Series(np.tile([1.,-1.],60))
    beta,se,_,_=hac_regression(y,pd.DataFrame(index=y.index),lags=1)
    assert abs(beta[0])<1e-12
    # sum(e²)=120; sum(e[t]e[t-1])=-119; Bartlett lag-one weight=1/2.
    assert np.isclose(se[0],1/120)


def test_label_quote_mask_preserves_real_predecessor_contract(tmp_path):
    from backtest.cta_diagnostics import quote_availability
    dates=pd.date_range('2020-01-01',periods=3)
    data=pd.DataFrame({('WH','dominant_id'):[np.nan]*3},index=dates)
    data.columns=pd.MultiIndex.from_tuples(data.columns)
    mapping=pd.DataFrame({'WH':['WS2005']*3},index=dates)
    directory=tmp_path/'research/daily/contracts';directory.mkdir(parents=True)
    frame=pd.DataFrame({'open':[10.,11.,12.]},index=pd.MultiIndex.from_product([['WS2005'],dates],names=['order_book_id','date']))
    frame.to_pickle(directory/'WS2005.pkl')
    mask=quote_availability(data,tmp_path,mapping)
    assert mask.WH.tolist()==[True,True,False]


def test_missing_flow_never_changes_identity_candidates():
    from strategies.momentum import member_diagnostic_weights
    dates=pd.bdate_range('2011-01-04',periods=25)
    identity=pd.DataFrame(np.tile(np.arange(10),(25,1)),index=dates,dtype=float)
    missing=identity*np.nan
    args=(identity,missing,identity,identity,identity*.001+.01,identity.notna())
    plain=member_diagnostic_weights(*args,book='persist_identity')
    veto=member_diagnostic_weights(*args,book='persist_identity_flow_veto')
    np.testing.assert_allclose(plain,veto)


def test_label_quote_mask_uses_mapping_when_input_has_no_contract_column(tmp_path):
    from backtest.cta_diagnostics import quote_availability
    dates=pd.date_range('2022-01-03',periods=3)
    data=pd.DataFrame({('AG','open'):[1.,1.,1.]},index=dates)
    data.columns=pd.MultiIndex.from_tuples(data.columns)
    mapping=pd.DataFrame({'AG':['AG2206']*3},index=dates)
    directory=tmp_path/'oos/daily/contracts';directory.mkdir(parents=True)
    frame=pd.DataFrame({'open':[5.,6.,7.]},index=pd.MultiIndex.from_product([['AG2206'],dates],names=['order_book_id','date']))
    frame.to_pickle(directory/'AG2206.pkl')
    mask=quote_availability(data,tmp_path,mapping)
    assert mask.AG.tolist()==[True,True,False]
