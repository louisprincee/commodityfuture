"""会员持仓与动量：收益跨越回归、共同样本残差 IC、条件延续检验。

只读取 backtest.cta_diagnostics 导出的信号和日收益，不构造仓位。
python -m research.member.momentum [--plot-only]
"""
from pathlib import Path
from math import erfc,sqrt
import argparse,json
import numpy as np
import pandas as pd
from research.ic.statistics import rank_corr,rank_residual,mean_inference,fixed_bh

PERIODS={'2011–2021':('2011-01-05','2021-12-31'),'2022–2025':('2022-01-01','2025-12-31'),'2011–2025':('2011-01-05','2025-12-31')}
BOOKS={'persist_identity_flow_veto':'持久身份 + 持仓流否决','persist_identity':'持久身份','ts_id_breadth_active_10d':'时序：身份分位 + 广度确认'}
WINDOWS=(20,60,242)


def hac_regression(y,x,lags=10):
    """OLS with an intercept and uncorrected Bartlett Newey–West covariance."""
    data=pd.concat([y.rename('y'),x],axis=1).dropna()
    a=np.column_stack([np.ones(len(data)),data.iloc[:,1:].to_numpy()]);b=data.y.to_numpy()
    if len(data)<120 or np.linalg.matrix_rank(a)<a.shape[1]:raise ValueError('insufficient or singular regression')
    beta=np.linalg.lstsq(a,b,rcond=None)[0];res=b-a@beta;score=a*res[:,None]
    meat=score.T@score
    for k in range(1,min(lags,len(data)-1)+1):
        gamma=score[k:].T@score[:-k];meat+=(1-k/(lags+1))*(gamma+gamma.T)
    bread=np.linalg.inv(a.T@a);se=np.sqrt(np.maximum(np.diag(bread@meat@bread),0))
    return beta,se,1-float(res@res)/float(((b-b.mean())**2).sum()),len(data)


def forward_sum(returns,h=10):
    """t+1 至 t+h 的真实开盘收益之和；任何缺失都使标签缺失。"""
    return returns.shift(-1).rolling(h,min_periods=h).sum().shift(-(h-1))


def fit(out):
    z=np.load(out/'research_inputs.npz');dates=pd.to_datetime(z['dates']);symbols=z['symbols'].tolist()
    get=lambda n:pd.DataFrame(z[n],index=dates,columns=symbols)
    eligible=get('eligible').astype(bool);signals={k:get(n).where(eligible) for k,n in [('持久身份','identity'),('5 日持仓流','flow'),('时序身份分位','ts_identity')]}
    close=get('close_return');returns=get('open_return');daily=pd.read_csv(out/'momentum_daily_returns.csv',index_col=0,parse_dates=True)
    y=forward_sum(returns);exit_date=pd.Series(dates,index=dates).shift(-11)
    momentum={h:close.rolling(h,min_periods=h).sum().where(eligible) for h in WINDOWS}
    correlations=[];spanning=[];incremental=[];continuation=[];evidence=[]
    for period,(start,end) in PERIODS.items():
        ix=(dates>=pd.Timestamp(start))&(dates<=pd.Timestamp(end));label=y.where(exit_date.le(pd.Timestamp(end)),axis=0)
        for h,mom in momentum.items():
            for name,score in signals.items():
                if name=='时序身份分位':
                    a,b=score.loc[ix],mom.loc[ix];pair=np.isfinite(a)&np.isfinite(b)
                    val=a.where(pair).rank().corrwith(b.where(pair).rank()).where(pair.sum().ge(120)).mean();kind='时序秩相关（品种均值）'
                else:val=rank_corr(score,mom,8)[0].loc[ix].mean();kind='截面秩相关（日均）'
                correlations.append(dict(period=period,signal=name,momentum_h=h,kind=kind,value=val))
            for name,score in list(signals.items())[:2]:
                common=np.isfinite(score)&np.isfinite(mom)&np.isfinite(label)
                raw=rank_corr(score.where(common),label.where(common),8)[0]
                resid=rank_residual(score.where(common),mom.where(common),8)
                ic=rank_corr(resid,label.where(common),8)[0];inf=mean_inference(ic.loc[ix],10)
                incremental.append(dict(period=period,test='残差 IC',signal=name,momentum_h=h,group='全部',raw=raw.loc[ix].mean(),mean=inf['mean_ic'],hac_se=inf['hac_se'],hac_t=inf['hac_t'],p=inf['p'],days=inf['days']))
                evidence.append(pd.DataFrame({'date':dates[ix],'period':period,'test':'残差 IC','signal':name,'momentum_h':h,'group':'全部','value':ic.loc[ix].to_numpy(),'raw_value':raw.loc[ix].to_numpy()}))
            score=signals['持久身份'];common=np.isfinite(score)&np.isfinite(mom)&np.isfinite(label)
            # Define momentum terciles before conditioning on identity availability.
            pct=mom.rank(axis=1,pct=True)
            for group,mask in [('赢家',pct.gt(2/3)),('输家',pct.le(1/3))]:
                mask &= common;median=score.where(mask).median(axis=1)
                high=mask&score.gt(median,axis=0);low=mask&score.le(median,axis=0)
                spread=label.where(high).mean(axis=1)-label.where(low).mean(axis=1)
                spread=spread.where(high.any(axis=1)&low.any(axis=1));inf=mean_inference(spread.loc[ix],10)
                incremental.append(dict(period=period,test='组内价差',signal='持久身份',momentum_h=h,group=group,raw=np.nan,mean=inf['mean_ic'],hac_se=inf['hac_se'],hac_t=inf['hac_t'],p=inf['p'],days=inf['days']))
                evidence.append(pd.DataFrame({'date':dates[ix],'period':period,'test':'组内价差','signal':'持久身份','momentum_h':h,'group':group,'value':spread.loc[ix].to_numpy()}))
                # Explicit directional continuation: aligned vs opposed SIGNED identity,
                # not merely above/below the median in a momentum tercile.
                aligned=mask&(score*mom).gt(0);opposed=mask&(score*mom).lt(0)
                signed=label*np.sign(mom);a=signed.where(aligned).mean(axis=1);b=signed.where(opposed).mean(axis=1)
                contrast=(a-b).where(aligned.sum(axis=1).ge(2)&opposed.sum(axis=1).ge(2))
                ci=mean_inference(contrast.loc[ix],10)
                continuation.append(dict(period=period,momentum_h=h,group=group,aligned_mean=a.loc[ix].where(contrast.loc[ix].notna()).mean(),opposed_mean=b.loc[ix].where(contrast.loc[ix].notna()).mean(),mean=ci['mean_ic'],hac_se=ci['hac_se'],hac_t=ci['hac_t'],p=ci['p'],days=ci['days']))
                evidence.append(pd.DataFrame({'date':dates[ix],'period':period,'test':'方向延续差','signal':'持久身份','momentum_h':h,'group':group,'value':contrast.loc[ix].to_numpy()}))
        d=daily.loc[start:end]
        for book,label_book in BOOKS.items():
            for h in [*WINDOWS,'joint']:
                keys=[f'{kind}_MOM_{w}' for w in (WINDOWS if h=='joint' else [h]) for kind in ['CS','TS']]
                beta,se,r2,n=hac_regression(d[book],d[keys]);t=np.divide(beta,se,out=np.full_like(beta,np.nan),where=se>0)
                row=dict(period=period,book=label_book,momentum_h=h,corr_cs=d[book].corr(d[keys[0]]),corr_ts=d[book].corr(d[keys[1]]),alpha_ann=beta[0]*242,alpha_se_ann=se[0]*242,alpha_t=t[0],alpha_p=erfc(abs(t[0])/sqrt(2)),r2=r2,book_ann=d[book].mean()*242,days=n)
                for j,key in enumerate(keys,1):row[key+'_beta']=beta[j];row[key+'_se']=se[j];row[key+'_t']=t[j]
                if h!='joint':row.update(beta_cs=beta[1],beta_cs_se=se[1],beta_cs_t=t[1],beta_ts=beta[2],beta_ts_se=se[2],beta_ts_t=t[2])
                spanning.append(row)
    inc=pd.DataFrame(incremental);cont=pd.DataFrame(continuation);span=pd.DataFrame(spanning)
    inc['bh_q']=inc.groupby(['period','test'],group_keys=False).p.transform(fixed_bh)
    cont['bh_q']=cont.groupby('period',group_keys=False).p.transform(fixed_bh)
    span['alpha_q']=span.groupby('period',group_keys=False).alpha_p.transform(fixed_bh)
    span.to_csv(out/'full_momentum_spanning.csv',index=False)
    pd.concat([inc.assign(family=inc.test.map({'残差 IC':'rank_residual','组内价差':'tercile_spread'})),cont.assign(test='方向延续差',signal='持久身份',family='signed_continuation')],ignore_index=True).to_csv(out/'full_momentum_tests.csv',index=False)
    view=[c for c in span if '_MOM_' not in c]
    for name,frame in [('momentum_spanning.csv',span[view]),('momentum_incremental.csv',inc[inc.signal.eq('持久身份')]),('momentum_signal_corr.csv',pd.DataFrame(correlations)),('momentum_continuation.csv',cont)]:frame.to_csv(out/name,index=False)
    daily_tests=pd.concat(evidence,ignore_index=True)
    daily_tests.to_csv(out/'momentum_daily_tests.csv',index=False)
    sensitivity=[]
    grouping=['period','test','signal','momentum_h','group']
    for keys,g in daily_tests.groupby(grouping):
        for lag in [10,20,60]:
            inf=mean_inference(g.set_index('date').value,lag)
            sensitivity.append(dict(zip(grouping,keys))|dict(hac_lags=lag,mean=inf['mean_ic'],hac_t=inf['hac_t'],p=inf['p'],days=inf['days']))
    sensitivity=pd.DataFrame(sensitivity)
    sensitivity['bh_q']=sensitivity.groupby(['period','test','hac_lags'],group_keys=False).p.transform(fixed_bh)
    sensitivity.to_csv(out/'full_momentum_hac_sensitivity.csv',index=False)
    (out/'momentum_definition.json').write_text(json.dumps({'windows':WINDOWS,'periods':PERIODS,'HAC_lags':10,'forward_label':'sum r[t+1:t+10], exit t+11 within each split; terminal placeholder excluded',
        'raw_ic':'matched support for each factor, momentum window and label','families':'within split: residual IC 2 signals*3 windows; tercile spread 2 groups*3 windows; signed continuation 2 groups*3 windows; return alpha 3 books*4 models',
        'continuation':'sign(momentum)*future return, signed identity aligned minus opposed; each subgroup >=2 names; exploratory already-read sample',
        'joint_model':'all six fixed CS/TS momentum return controls together; no selection or strategy change'},ensure_ascii=False,indent=2))


def plots(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial Unicode MS','Microsoft YaHei','Noto Sans CJK SC','SimHei','DejaVu Sans'],'axes.unicode_minus':False,'font.size':10})
    span=pd.read_csv(out/'momentum_spanning.csv');span['momentum_h']=span.momentum_h.astype(str)
    inc=pd.read_csv(out/'momentum_incremental.csv');corr=pd.read_csv(out/'momentum_signal_corr.csv');cont=pd.read_csv(out/'momentum_continuation.csv')
    colors=['#315878','#D49A59','#59988F'];periods=list(PERIODS)
    main=span[span.book.eq('持久身份 + 持仓流否决')&span.momentum_h.ne('joint')]
    fig,axes=plt.subplots(1,4,figsize=(15,4.5))
    for k,p in enumerate(periods):
        q=main[main.period.eq(p)].set_index('momentum_h').loc[['20','60','242']];x=np.arange(3)+(k-1)*.18
        for ax,value,se,scale in [(axes[0],'alpha_ann','alpha_se_ann',100),(axes[1],'beta_cs','beta_cs_se',1),(axes[2],'beta_ts','beta_ts_se',1)]:ax.errorbar(x,q[value]*scale,yerr=1.96*q[se]*scale,fmt='o',color=colors[k],label=p,capsize=3,ms=4)
        axes[3].bar(x,q.r2,width=.17,color=colors[k],label=p)
    for ax,title in zip(axes,['年化 alpha / %','截面动量载荷','时序动量载荷','解释方差 R²']):
        ax.set_title(title);ax.set_xticks(range(3),['20日','60日','242日']);ax.axhline(0,color='#AAA',lw=.7);ax.spines[['top','right']].set_visible(False)
    axes[0].legend(frameon=False,fontsize=8);fig.suptitle('主策略收益对截面、时序动量收益的回归 · Newey–West 95% 区间',fontsize=14)
    fig.tight_layout();fig.savefig(out/'momentum_regression.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for k,p in enumerate(periods):
        q=main[main.period.eq(p)].set_index('momentum_h').loc[['20','60','242']];x=np.arange(3)+(k-1)*.17
        axes[0,0].errorbar(x,q.alpha_ann*100,yerr=1.96*q.alpha_se_ann*100,fmt='o',capsize=3,color=colors[k],label=p)
        for ax,test,group in [(axes[0,1],'残差 IC','全部'),(axes[1,0],'组内价差','赢家'),(axes[1,1],'组内价差','输家')]:
            q=inc[inc.period.eq(p)&inc.signal.eq('持久身份')&inc.test.eq(test)&inc.group.eq(group)].set_index('momentum_h').loc[list(WINDOWS)]
            scale=1 if test=='残差 IC' else 100;ax.errorbar(x,q['mean']*scale,yerr=1.96*q.hac_se*scale,fmt='o',capsize=3,color=colors[k])
    for ax,title in zip(axes.ravel(),['动量控制后的年化 alpha / %','共同样本残差 IC','赢家组身份高减低 / 百分点','输家组身份高减低 / 百分点']):
        ax.set_title(title);ax.set_xticks(range(3),['20日','60日','242日']);ax.axhline(0,color='#AAA',lw=.7);ax.spines[['top','right']].set_visible(False)
    axes[0,0].legend(frameon=False);fig.tight_layout();fig.savefig(out/'momentum_relation.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    for ax,p in zip(axes,periods[:2]):
        for k,group in enumerate(['赢家','输家']):
            q=cont[cont.period.eq(p)&cont.group.eq(group)].set_index('momentum_h').loc[list(WINDOWS)];x=np.arange(3)+(k-.5)*.18
            ax.errorbar(x,q['mean']*100,yerr=1.96*q.hac_se*100,fmt='o',color=colors[k],capsize=4,label=group)
        ax.set_title(p);ax.set_xticks(range(3),['20日','60日','242日']);ax.axhline(0,color='#AAA',lw=.7);ax.set_ylabel('方向一致减方向相反 / 百分点');ax.legend(frameon=False);ax.spines[['top','right']].set_visible(False)
    fig.suptitle('直接检验动量延续：沿动量方向的未来10日收益差（探索性）');fig.tight_layout();fig.savefig(out/'momentum_continuation.png',dpi=180);plt.close(fig)
    full=corr[corr.period.eq('2011–2025')];left=full.pivot(index='signal',columns='momentum_h',values='value').reindex(columns=list(WINDOWS))
    right=pd.DataFrame({f'{"截面" if kind=="cs" else "时序"}{h}':span[span.period.eq('2011–2025')&span.momentum_h.eq(str(h))].set_index('book')[f'corr_{kind}'] for kind in ['cs','ts'] for h in WINDOWS})
    fig,axes=plt.subplots(1,2,figsize=(14,4.2))
    for ax,frame,title in [(axes[0],left,'信号相关'),(axes[1],right,'策略日净收益相关')]:
        ax.imshow(frame.to_numpy(),cmap='RdBu_r',vmin=-.5,vmax=.5,aspect='auto');ax.set_yticks(range(len(frame)),frame.index);ax.set_xticks(range(len(frame.columns)),frame.columns);ax.set_title(title)
        for i in range(len(frame)):
            for j in range(len(frame.columns)):ax.text(j,i,f'{frame.iloc[i,j]:.2f}',ha='center',va='center')
    fig.tight_layout();fig.savefig(out/'momentum_corr.png',dpi=180);plt.close(fig)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,default=Path('runs/strategies/cta_member'));ap.add_argument('--plot-only',action='store_true');a=ap.parse_args()
    if not a.plot_only:fit(a.output)
    plots(a.output)


if __name__=='__main__':main()
