"""从原 CTA 账本恢复诊断输入和固定动量对照组合，不改变任何现役策略。

python -m backtest.cta_diagnostics --source-root ../backtest_cta_pack
随后运行 python -m research.member.momentum 和 python -m research.member.cta_plots。
原参数敏感性的逐日 CSV 是单位拷入的检查点；没有历史目标权重的实验不伪称能从行情完全复原。
"""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import pandas as pd
from strategies.momentum import momentum_weights, member_diagnostic_weights

BOOKS = {'sticky_net':'粘性净多', 'persist_identity':'持久身份',
         'persist_identity_flow_veto':'持久身份 + 持仓流否决',
         'ts_id_breadth_active_10d':'时序：身份分位 + 广度确认'}
PERIODS = {'2011–2021':('2011-01-05','2021-12-31'),
           '2022–2025':('2022-01-01','2025-12-31'), '2011–2025':('2011-01-05','2025-12-31')}


def metrics(r):
    r=r.dropna();nav=(1+r).cumprod()
    return dict(days=len(r), net_ann=r.mean()*242, sharpe=r.mean()/r.std()*np.sqrt(242),
                max_dd=(nav/nav.cummax().clip(lower=1)-1).min())


def quote_availability(data, data_root, stitched=None):
    """预测标签不继承框架将未知收益填零的约定。只读真实同合约报价。"""
    dates=data.index;next_dates=pd.Series(dates,index=dates).shift(-1)
    symbols=data.columns.get_level_values(0).unique()
    if 'dominant_id' in data.columns.get_level_values(1):
        maps=data.xs('dominant_id',axis=1,level=1).copy()
    else:
        # 框架输入不含主力代码时，完全使用传入的真实合约映射
        maps=pd.DataFrame(np.nan,index=dates,columns=symbols,dtype=object)
    if stitched is not None:
        # WH/WS, OI/RO, MA/ME etc. retain actual historical contract codes.
        # Vendor 88 identifiers do not cover all pre-rename observations.
        maps=stitched.reindex_like(maps).combine_first(maps)
    valid=pd.DataFrame(False,index=dates,columns=symbols)
    for symbol in symbols:
        ids=maps[symbol]
        for contract in ids.dropna().unique():
            parts=[]
            for partition in ['research','oos']:
                path=data_root/partition/'daily/contracts'/f'{contract}.pkl'
                if path.exists():
                    frame=pd.read_pickle(path)
                    if not frame.empty:parts.append(frame.reset_index().set_index('date').open)
            if not parts:continue
            quote=pd.concat(parts);assert quote.index.is_unique
            first=quote.reindex(dates);last=quote.reindex(next_dates);last.index=dates
            valid.loc[ids.eq(contract),symbol]=(first.gt(0)&last.gt(0)).loc[ids.eq(contract)]
    return valid


def dominant_map(panel,symbols):
    """研究期用日面板的真实主力代码（含更名前合约），2022–2025 用米筐 rank1 主力；两段日期不重叠。"""
    from src.data import load_dominant
    research=panel.pivot(index='date',columns='symbol',values='c1_contract')
    oos=pd.DataFrame({s:load_dominant(s,1,'oos') for s in symbols})
    assert research.index.max()<oos.index.min()
    return pd.concat([research,oos.reindex(columns=research.columns.union(oos.columns))])


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source-root',type=Path,default=Path('../backtest_cta_pack'))
    ap.add_argument('--output',type=Path,default=Path('runs/strategies/cta_member'))
    ap.add_argument('--check-sensitivity',action='store_true',help='重建既定24项参数网格，只对比，不覆盖单位拷入的日收益')
    args=ap.parse_args();source=args.source_root.resolve();out=args.output;out.mkdir(parents=True,exist_ok=True)
    inp=source/'data/member_daily_input.pkl';factor=source/'20100101-20251231/member_factors_20100101-20251231.npz'
    if not factor.exists():factor=source/'member_factors_20100101-20251231.npz'
    if not inp.exists():
        replay_checkpoint(out)
        if args.check_sensitivity:check_sensitivity(out)
        return
    data=pd.read_pickle(inp);z=np.load(factor)
    symbols=data.columns.get_level_values(0).unique().tolist();dates=data.index
    assert dates.max()<=pd.Timestamp('2025-12-31') and dates.is_unique
    cols=[str(s) for s in z['symbols']]
    arrays={n:pd.DataFrame(z[k],index=pd.to_datetime(z['dates']),columns=cols).reindex(index=dates,columns=symbols)
            for n,k in [('identity','sticky_persist_identity'),('flow','sticky_flow5'),('ts_identity','ts_identity'),('breadth','sticky_flow_breadth')]}
    close=data.xs('member_primary_return',axis=1,level=1).reindex(columns=symbols)
    turnover=data.xs('member_turnover',axis=1,level=1).reindex(columns=symbols)
    volume=data.xs('member_primary_volume',axis=1,level=1).reindex(columns=symbols)
    eligible=turnover.rolling(242,min_periods=242).median().ge(5e8)&volume.gt(0)&np.isfinite(close)
    paths={b:source/f'results/original_weight/{b}_100_[1]/income/income_2011.pkl' for b in BOOKS}
    ledgers={b:pd.read_pickle(p) for b,p in paths.items()}
    first=ledgers['persist_identity_flow_veto']
    returns=first.xs('day_ret',axis=1,level=1).reindex(index=dates,columns=symbols)
    daily=pd.DataFrame(index=dates);weights={}
    for b,f in ledgers.items():
        w=f.xs('share',axis=1,level=1).reindex(index=dates,columns=symbols).fillna(0)
        fees=f.xs('transaction',axis=1,level=1).reindex_like(w).fillna(0)*.00025
        net=(w*returns-fees).sum(axis=1)
        np.testing.assert_allclose(net, f['PORTFOLIO','net_value']-1,atol=1e-12)
        daily[b]=net;weights[b]=w
    # Imported daily experiments are the controlling checkpoint for report accounts.
    checkpoint=out/'param_sensitivity_daily.csv'
    if checkpoint.exists():
        saved=pd.read_csv(checkpoint,parse_dates=['date'])
        for b in ['persist_identity','persist_identity_flow_veto','ts_id_breadth_active_10d']:
            q=saved[saved.study.eq('holding')&saved.book.eq(b)&saved.holding.eq(10)].set_index('date').daily_net
            daily.loc[q.index,b]=q
    rows=[]
    for h in [20,60,242]:
        mom=close.rolling(h,min_periods=h).sum()
        for kind in ['CS','TS']:
            w=momentum_weights(mom,close,eligible,kind=kind)
            cost=w.diff().abs().fillna(w.abs())*.00025
            net=(w*returns-cost).sum(axis=1);key=f'{kind}_MOM_{h}';daily[key]=net
            for p,(start,end) in PERIODS.items():
                rr=net.loc[start:end];ww=w.loc[start:end]
                rows.append(dict(book=f'{"截面" if kind=="CS" else "时序"}动量 {h} 日',period=p,
                                 **metrics(rr),turnover=cost.loc[start:end].sum(axis=1).mean()/.00025,
                                 gross=ww.abs().sum(axis=1).mean(),avg_active_names=ww.ne(0).sum(axis=1).mean()))
    for b in ['persist_identity_flow_veto','persist_identity','ts_id_breadth_active_10d']:
        for p,(start,end) in PERIODS.items():
            rows.append(dict(book=BOOKS[b],period=p,**metrics(daily[b].loc[start:end])))
    books=pd.DataFrame(rows)
    existing=out/'momentum_books.csv'
    if existing.exists():
        audit=out/'momentum_reproduction_check.csv'
        if audit.exists():
            previous=pd.read_csv(audit)
            imported=previous[['book','period']+[k+'_imported' for k in ['net_ann','sharpe','max_dd']]].rename(columns={k+'_imported':k for k in ['net_ann','sharpe','max_dd']})
        else:
            imported=pd.read_csv(existing)
        comparison=books.merge(imported,on=['book','period'],suffixes=('_recomputed','_imported'))
        for k in ['net_ann','sharpe','max_dd']:comparison[k+'_difference']=comparison[k+'_recomputed']-comparison[k+'_imported']
        comparison.to_csv(out/'momentum_reproduction_check.csv',index=False)
    books.to_csv(existing,index=False)
    # The last saved framework return is zero because no next opening quote exists.
    # Keep it for account reproduction, mark it unavailable in predictive labels.
    panel_path=Path(__file__).resolve().parents[1]/'runs/research/panel/daily_panel.parquet'
    panel=pd.read_parquet(panel_path,columns=['date','symbol','c1_contract'])
    valid=quote_availability(data,Path(__file__).resolve().parents[1]/'data',dominant_map(panel,symbols))
    label_returns=returns.where(valid);label_returns.iloc[-1]=np.nan
    pd.DataFrame({'symbol':symbols,'valid_quote_days':valid.sum().reindex(symbols).to_numpy(),
                  'eligible_but_quote_missing':(eligible&~valid).sum().reindex(symbols).to_numpy()}).to_csv(out/'label_quote_coverage.csv',index=False)
    np.savez_compressed(out/'research_inputs.npz',dates=dates.strftime('%Y-%m-%d').to_numpy(dtype='U10'),
                        symbols=np.array(symbols,dtype='U16'),**{n:a.to_numpy() for n,a in arrays.items()},
                        close_return=close.to_numpy(),open_return=label_returns.to_numpy(),account_return=returns.to_numpy(),eligible=eligible.to_numpy())
    daily.loc['2011-01-05':].to_csv(out/'momentum_daily_returns.csv',index_label='date')
    main_w=weights['persist_identity_flow_veto']
    np.savez_compressed(out/'account_weights.npz',dates=dates.strftime('%Y-%m-%d').to_numpy(dtype='U10'),
                        symbols=np.array(symbols,dtype='U16'),main_weights=main_w.to_numpy())
    save_attribution(out,main_w,returns)
    all_paths=[inp,factor,panel_path,*paths.values()]
    manifest={'inputs_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in all_paths},
              'source':'original saved CTA account and frozen member factors; same-contract open returns, not vendor 888 changes',
              'fee':.00025,'annualization':242,'controls':[20,60,242],
              'scope':'2011-2025 descriptive reanalysis of already-read results; not new OOS or parameter selection',
              'label_boundary':'last framework placeholder is missing for predictive labels; each split requires exit date within split',
              'sensitivity_provenance':'imported daily sensitivity CSVs are preserved checkpoints; reconstructed parameter rules can be checked, original historical variant target weights were not supplied',
              'exported_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [out/'research_inputs.npz',out/'account_weights.npz']}}
    (out/'reproduction.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    print('Saved inputs, daily control returns, benchmark reproduction checks and exact attribution.')
    if args.check_sensitivity:check_sensitivity(out)


def save_attribution(out,main_w,returns):
    long=main_w.clip(lower=0);short=main_w.clip(upper=0)
    long_net=long*returns-long.diff().abs().fillna(long.abs())*.00025
    short_net=short*returns-short.diff().abs().fillna(short.abs())*.00025
    parts=pd.concat({'多头':long_net.loc['2011-01-05':].sum(),'空头':short_net.loc['2011-01-05':].sum()},axis=1)
    names=pd.read_csv(out/'symbol_side_total.csv').set_index('symbol')[['name','sector']]
    active=parts.abs().sum(axis=1).gt(1e-12);parts=parts[active].join(names)
    assert parts['sector'].notna().all(),'missing existing presentation mapping'
    parts.rename_axis('symbol').to_csv(out/'symbol_side_total.csv',encoding='utf-8-sig')
    periods=[];years=[]
    for side,frame in [('多头',long_net),('空头',short_net)]:
        for p,(start,end) in list(PERIODS.items())[:2]:
            totals=frame.loc[start:end].mean()*242
            for sector,g in parts.groupby('sector'):periods.append(dict(period=p,sector=sector,side=side,annual_contribution=totals[g.index].sum()))
        for year in range(2011,2026):
            totals=frame.loc[str(year)].sum()
            for sector,g in parts.groupby('sector'):years.append(dict(year=year,sector=sector,side=side,contribution=totals[g.index].sum()))
    pd.DataFrame(periods).to_csv(out/'sector_side_period.csv',index=False)
    pd.DataFrame(years).to_csv(out/'sector_side_yearly.csv',index=False)


def replay_checkpoint(out):
    """The copied repository can replay controls without the external CTA package."""
    z=np.load(out/'research_inputs.npz');dates=pd.to_datetime(z['dates']);symbols=z['symbols'].tolist()
    close=pd.DataFrame(z['close_return'],index=dates,columns=symbols)
    eligible=pd.DataFrame(z['eligible'],index=dates,columns=symbols)
    returns=pd.DataFrame(z['account_return'],index=dates,columns=symbols).fillna(0)
    daily=pd.read_csv(out/'momentum_daily_returns.csv',index_col=0,parse_dates=True)
    account=np.load(out/'account_weights.npz')
    main_w=pd.DataFrame(account['main_weights'],index=pd.to_datetime(account['dates']),columns=account['symbols']).reindex_like(returns)
    actual=(main_w*returns-main_w.diff().abs().fillna(main_w.abs())*.00025).sum(axis=1).reindex(daily.index)
    np.testing.assert_allclose(actual,daily.persist_identity_flow_veto,atol=1e-12)
    save_attribution(out,main_w,returns)
    rows=[]
    for h in [20,60,242]:
        for kind in ['CS','TS']:
            w=momentum_weights(close.rolling(h,min_periods=h).sum(),close,eligible,kind=kind)
            r=(w*returns-w.diff().abs().fillna(w.abs())*.00025).sum(axis=1)
            daily[f'{kind}_MOM_{h}']=r.reindex(daily.index)
            for period,(start,end) in PERIODS.items():
                rows.append(dict(book=f'{"截面" if kind=="CS" else "时序"}动量 {h} 日',period=period,**metrics(r.loc[start:end]),turnover=w.diff().abs().loc[start:end].sum(axis=1).mean(),gross=w.loc[start:end].abs().sum(axis=1).mean(),avg_active_names=w.loc[start:end].ne(0).sum(axis=1).mean()))
    for b in ['persist_identity_flow_veto','persist_identity','ts_id_breadth_active_10d']:
        for period,(start,end) in PERIODS.items():rows.append(dict(book=BOOKS[b],period=period,**metrics(daily[b].loc[start:end])))
    pd.DataFrame(rows).to_csv(out/'momentum_books.csv',index=False)
    daily.to_csv(out/'momentum_daily_returns.csv',index_label='date')
    print('Replayed fixed controls from in-repository checkpoint; original sensitivity daily records remain inputs.')


def check_sensitivity(out):
    z=np.load(out/'research_inputs.npz');dates=pd.to_datetime(z['dates']);symbols=z['symbols']
    get=lambda n:pd.DataFrame(z[n],index=dates,columns=symbols)
    reference=pd.read_csv(out/'param_sensitivity_daily.csv',parse_dates=['date'])
    rows=[]
    for cfg,g in reference.groupby(['study','book','tail_share','holding','veto_q'],dropna=False):
        study,book,tail,holding,veto=cfg
        w=member_diagnostic_weights(get('identity'),get('flow'),get('ts_identity'),get('breadth'),get('close_return'),get('eligible').astype(bool),
                                    book=book,tail=.1 if pd.isna(tail) else tail,holding=int(holding),veto=.2 if pd.isna(veto) else veto)
        r=(w*get('account_return').fillna(0)-w.diff().abs().fillna(w.abs())*.00025).sum(axis=1)
        saved=g.set_index('date').daily_net;difference=r.reindex(saved.index)-saved
        rows.append(dict(study=study,book=book,tail_share=tail,holding=holding,veto_q=veto,
                         max_daily_difference=difference.abs().max(),different_days=int(difference.abs().gt(1e-12).sum()),
                         annual_difference=difference.mean()*242))
    pd.DataFrame(rows).to_csv(out/'sensitivity_reproduction_check.csv',index=False)


if __name__=='__main__':main()
