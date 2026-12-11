"""会员持仓与动量：信号相关、收益跨越回归、共同样本残差 IC。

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
    correlations=[];spanning=[];single=[];incremental=[];evidence=[]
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
        d=daily.loc[start:end]
        for book,label_book in BOOKS.items():
            for h in [*WINDOWS,'joint']:
                keys=[f'{kind}_MOM_{w}' for w in (WINDOWS if h=='joint' else [h]) for kind in ['CS','TS']]
                beta,se,r2,n=hac_regression(d[book],d[keys]);t=np.divide(beta,se,out=np.full_like(beta,np.nan),where=se>0)
                row=dict(period=period,book=label_book,momentum_h=h,corr_cs=d[book].corr(d[keys[0]]),corr_ts=d[book].corr(d[keys[1]]),alpha_ann=beta[0]*242,alpha_se_ann=se[0]*242,alpha_t=t[0],alpha_p=erfc(abs(t[0])/sqrt(2)),r2=r2,book_ann=d[book].mean()*242,days=n)
                for j,key in enumerate(keys,1):row[key+'_beta']=beta[j];row[key+'_se']=se[j];row[key+'_t']=t[j]
                if h!='joint':row.update(beta_cs=beta[1],beta_cs_se=se[1],beta_cs_t=t[1],beta_ts=beta[2],beta_ts_se=se[2],beta_ts_t=t[2])
                # 均值分解：策略年化 = alpha + 各动量 β × 该动量组合年化，OLS 含截距时严格成立
                sample=pd.concat([d[book],d[keys]],axis=1).dropna();contrib=beta[1:]*sample[keys].mean().to_numpy()*242
                row['contrib_mom_ann']=contrib.sum()
                if h!='joint':row.update(contrib_cs_ann=contrib[0],contrib_ts_ann=contrib[1])
                assert abs(row['alpha_ann']+contrib.sum()-sample[book].mean()*242)<1e-12
                spanning.append(row)
            # 单变量对照：每次只放一个同窗口动量组合
            for h in WINDOWS:
                for kind,name in [('CS','截面动量'),('TS','时序动量')]:
                    beta,se,r2,n=hac_regression(d[book],d[[f'{kind}_MOM_{h}']])
                    single.append(dict(period=period,book=label_book,momentum_h=h,control=name,alpha_ann=beta[0]*242,alpha_t=beta[0]/se[0],
                                       alpha_p=erfc(abs(beta[0]/se[0])/sqrt(2)),beta=beta[1],beta_se=se[1],beta_t=beta[1]/se[1],r2=r2,days=n))
    inc=pd.DataFrame(incremental);span=pd.DataFrame(spanning)
    inc['bh_q']=inc.groupby(['period','test'],group_keys=False).p.transform(fixed_bh)
    span['alpha_q']=span.groupby('period',group_keys=False).alpha_p.transform(fixed_bh)
    one=pd.DataFrame(single);one['alpha_q']=one.groupby('period',group_keys=False).alpha_p.transform(fixed_bh)
    one.to_csv(out/'momentum_single_factor.csv',index=False)
    span.to_csv(out/'full_momentum_spanning.csv',index=False)
    inc.assign(family='rank_residual').to_csv(out/'full_momentum_tests.csv',index=False)
    view=[c for c in span if '_MOM_' not in c]
    for name,frame in [('momentum_spanning.csv',span[view]),('momentum_incremental.csv',inc[inc.signal.eq('持久身份')]),('momentum_signal_corr.csv',pd.DataFrame(correlations))]:frame.to_csv(out/name,index=False)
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
        'raw_ic':'matched support for each factor, momentum window and label','families':'within split: residual IC 2 signals*3 windows; return alpha 3 books*4 models; single-control alpha 3 books*3 windows*2 controls',
        'joint_model':'all six fixed CS/TS momentum return controls together; no selection or strategy change'},ensure_ascii=False,indent=2))


INK,MUTED,GRID,EDGE,LIGHT='#182634','#5b6a76','#e6ebef','#d2dce4','#c9d3dc'
BLUE,ORANGE,GREEN='#2f7bbf','#c8692c','#3d9a6e'
STYLE={'font.family':'sans-serif','font.sans-serif':['DengXian','Microsoft YaHei','SimHei'],'axes.unicode_minus':False,
       'text.color':INK,'xtick.color':INK,'ytick.color':MUTED}
PLOT_PERIODS={'2011–2021':'研究期 2011–2021','2022–2025':'样本外 2022–2025'}
def _frame(ax,unit='',axis='y'):
    from matplotlib.ticker import FuncFormatter,MaxNLocator
    target=ax.yaxis if axis=='y' else ax.xaxis
    target.set_major_locator(MaxNLocator(nbins=6,steps=[1,2,2.5,5,10]))
    target.set_major_formatter(FuncFormatter(lambda v,_:f'{v:g}{unit}'))
    ax.grid(axis=axis,color=GRID,linewidth=.8);ax.set_axisbelow(True)
    ax.spines[['top','right']].set_visible(False);ax.spines[['left','bottom']].set_color(EDGE)
    ax.tick_params(length=0,pad=6,labelsize=11)


def _positions(i,n=3,step=1.):
    return i*(n-1)*step+i*2.+np.arange(n)*step


def _period_axis(ax,n=3,step=1.):
    """左组研究期、右组样本外，组名写在刻度下方。"""
    from matplotlib.transforms import blended_transform_factory
    groups=[_positions(i,n,step) for i in range(len(PLOT_PERIODS))]
    ax.set_xticks(np.concatenate(groups),[f'{h} 日' for _ in PLOT_PERIODS for h in WINDOWS],fontsize=11.5)
    ax.set_xlim(groups[0][0]-.6*step,groups[-1][-1]+.6*step)
    ax.axvline((groups[0][-1]+groups[1][0])/2,color=EDGE,linewidth=.9,linestyle=(0,(3,3)))
    for g,name in zip(groups,PLOT_PERIODS.values()):
        ax.text(g.mean(),-.12,name,ha='center',va='top',fontsize=11.5,
                transform=blended_transform_factory(ax.transData,ax.transAxes))


def _heading(fig,title,subtitle=None,x=.05):
    fig.text(x,.955,title,fontsize=17,va='center')
    if subtitle:fig.text(x,.905,subtitle,fontsize=11.5,color=MUTED,va='center')


def plot_corr(out,corr,span):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    corr=corr[corr.period.eq('2011–2025')];span=span[span.period.eq('2011–2025')]
    signals=['持久身份','5 日持仓流']
    left=np.array([[corr[corr.signal.eq(g)&corr.momentum_h.eq(h)].value.iloc[0] for h in WINDOWS] for g in signals])
    right=np.array([[span[span.book.eq(b)&span.momentum_h.eq(str(h))][f'corr_{k}'].iloc[0] for k in ('cs','ts') for h in WINDOWS]
                    for b in BOOKS.values()])
    cmap=LinearSegmentedColormap.from_list('div',['#2f6fb3','#f3f4f6','#c4452f']);limit=.4
    W,H,cw,ch,top=15.,6.6,1.08,.78,4.3
    fig=plt.figure(figsize=(W,H))

    def cells(x0,values,rows,columns):
        nr,nc=values.shape
        ax=fig.add_axes([x0/W,(top-nr*ch)/H,nc*cw/W,nr*ch/H])
        ax.imshow(values,cmap=cmap,vmin=-limit,vmax=limit,aspect='auto')
        for i in range(nr):
            for j in range(nc):
                v=0. if abs(values[i,j])<.005 else values[i,j]
                ax.text(j,i,f'{v:.2f}',ha='center',va='center',fontsize=14.5,color='white' if abs(v)>.25 else INK)
        ax.set_xticks(range(nc),columns,fontsize=12);ax.set_yticks(range(nr),rows,fontsize=13)
        ax.set_xticks(np.arange(nc+1)-.5,minor=True);ax.set_yticks(np.arange(nr+1)-.5,minor=True)
        ax.grid(which='minor',color='white',linewidth=3);ax.tick_params(which='both',length=0,pad=9)
        ax.xaxis.tick_top();ax.spines[:].set_visible(False)
        return ax
    a=cells(1.25,left,signals,[f'{h} 日动量' for h in WINDOWS])
    b=cells(7.55,right,['主策略：持久身份 + 持仓流否决','持久身份','时序策略：身份分位 + 广度确认'],[f'{h} 日' for h in WINDOWS]*2)
    b.axvline(2.5,color='white',linewidth=9)
    for x,text in ((1,'截面动量组合'),(4,'时序动量组合')):
        b.text(x,-1.08,text,ha='center',va='bottom',fontsize=13)
        b.plot([x-1.4,x+1.4],[-1.,-1.],color=EDGE,linewidth=1.2,clip_on=False)
    b.set_ylim(len(BOOKS)-.5,-.5)
    for ax,title,sub in ((a,'信号像不像动量','两个排名每天的相关系数，取 15 年平均'),(b,'收益是否跟着动量组合走','两条日收益曲线的相关系数')):
        ax.text(-.5,-2.1,title,fontsize=15,ha='left',va='bottom');ax.text(-.5,-1.68,sub,fontsize=11.5,color=MUTED,ha='left',va='bottom')
    bar=fig.add_axes([1.25/W,(top-3*ch+.08)/H,3*cw/W,.14/H])
    bar.imshow(np.linspace(-limit,limit,256)[None,:],cmap=cmap,aspect='auto',extent=(-limit,limit,0,1))
    bar.set_yticks([]);bar.set_xticks([-.4,-.2,0,.2,.4],['-0.4','-0.2','0','0.2','0.4'],fontsize=10.5)
    bar.tick_params(length=0,pad=4,colors=MUTED);bar.spines[:].set_visible(False)
    bar.text(-limit,1.5,'负相关',ha='left',va='bottom',fontsize=11,color=MUTED);bar.text(limit,1.5,'正相关',ha='right',va='bottom',fontsize=11,color=MUTED)
    fig.text(.25/W,6.35/H,'与动量的相关性（全期 2011–2025）',fontsize=17,va='center')
    fig.savefig(out/'momentum_corr.png',dpi=200,bbox_inches='tight',pad_inches=.3);plt.close(fig)


def plot_decomposition(out,span):
    """策略算术年化收益与扣除同窗口截面、时序动量后的年化 alpha 并排；两者之差为动量解释的部分。"""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    books=[('persist_identity_flow_veto','主策略：持久身份 + 持仓流否决'),('ts_id_breadth_active_10d','时序策略：身份分位 + 广度确认')]
    fig,axes=plt.subplots(1,2,figsize=(15.,6.2),sharey=True);fig.subplots_adjust(left=.05,right=.99,top=.74,bottom=.15,wspace=.08)
    for ax,(book,title) in zip(axes,books):
        q=span[span.book.eq(BOOKS[book])]
        for i,p in enumerate(PLOT_PERIODS):
            rows=q[q.period.eq(p)].set_index('momentum_h').loc[[str(h) for h in WINDOWS]];x=_positions(i)
            total=np.full(3,rows.book_ann.iloc[0]*100);alpha=rows.alpha_ann.to_numpy()*100
            for dx,v,color,ink in [(-.19,total,LIGHT,INK),(.19,alpha,BLUE,'white')]:
                ax.bar(x+dx,v,.36,color=color,zorder=2)
                # 数值写在柱内顶端，不压网格线和相邻柱
                for xi,vi in zip(x+dx,v):ax.text(xi,vi-.35,f'{vi:.1f}',ha='center',va='top',fontsize=10.5,color=ink,zorder=4)
        ax.axhline(0,color=INK,linewidth=.9,zorder=3);_frame(ax,'%');_period_axis(ax);ax.set_ylim(0,15.5)
        ax.set_title(title,loc='left',fontsize=15,pad=12)
    _heading(fig,'扣除动量之后，策略还剩多少收益','同一窗口的截面、时序动量一起放进回归；两根柱子差得越少，说明动量能解释的越少')
    fig.legend([Patch(color=LIGHT),Patch(color=BLUE)],['策略本身的年化收益','扣除动量后的年化 alpha'],loc='upper right',
               bbox_to_anchor=(.99,.975),ncol=2,frameon=False,fontsize=12,handlelength=1.4,columnspacing=1.8)
    fig.savefig(out/'momentum_decomposition.png',dpi=200);plt.close(fig)


def plot_loadings(out,span,single):
    """动量 β：只放一个动量（空心）与两个一起放（实心），竖线为 Newey–West 95% 区间。"""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    panels=[('persist_identity_flow_veto','截面动量','cs',BLUE,'主策略的截面动量 β'),
            ('persist_identity_flow_veto','时序动量','ts',ORANGE,'主策略的时序动量 β'),
            ('ts_id_breadth_active_10d','时序动量','ts',ORANGE,'时序策略的时序动量 β')]
    fig,axes=plt.subplots(1,3,figsize=(15.,5.9),sharey=True);fig.subplots_adjust(left=.05,right=.99,top=.73,bottom=.16,wspace=.1)
    for ax,(book,control,key,color,title) in zip(axes,panels):
        for i,p in enumerate(PLOT_PERIODS):
            x=_positions(i,step=1.5)
            one=single[single.book.eq(BOOKS[book])&single.control.eq(control)&single.period.eq(p)].set_index('momentum_h').loc[list(WINDOWS)]
            two=span[span.book.eq(BOOKS[book])&span.period.eq(p)].set_index('momentum_h').loc[[str(h) for h in WINDOWS]]
            for dx,v,se,filled in [(-.22,one.beta.to_numpy(),one.beta_se.to_numpy(),False),(.22,two[f'beta_{key}'].to_numpy(),two[f'beta_{key}_se'].to_numpy(),True)]:
                ax.errorbar(x+dx,v,yerr=1.96*se,fmt='none',ecolor=color,elinewidth=1.8,capsize=0,alpha=.55 if not filled else 1,zorder=2)
                ax.scatter(x+dx,v,s=70,color=color if filled else 'white',edgecolor=color,linewidth=1.8,zorder=3)
            for xi,v in zip(x+.22,two[f'beta_{key}']):
                ax.annotate(f'{v:.2f}',(xi,v),xytext=(9,0),textcoords='offset points',ha='left',va='center',fontsize=10,zorder=4)
        ax.axhline(0,color=INK,linewidth=.9,zorder=1);_frame(ax);_period_axis(ax,step=1.5);ax.set_title(title,loc='left',fontsize=15,pad=12)
    _heading(fig,'动量 β：动量组合涨 1%，策略平均跟着涨多少','β 为回归系数；竖线为 95% 置信区间，不跨过 0 即显著')
    fig.legend([Line2D([],[],marker='o',color=MUTED,markerfacecolor='white',markersize=8,linewidth=0),
                Line2D([],[],marker='o',color=MUTED,markersize=8,linewidth=0)],['只放这一个动量','截面、时序动量一起放'],
               loc='upper right',bbox_to_anchor=(.99,.975),ncol=2,frameon=False,fontsize=12,columnspacing=1.8)
    fig.savefig(out/'momentum_regression.png',dpi=200);plt.close(fig)


def plot_residual_ic(out,inc):
    """持久身份的 10 日 IC：虚线为不控制动量，点为控制动量后；实心为 BH q < 0.05。"""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    ic=inc[inc.test.eq('残差 IC')&inc.signal.eq('持久身份')]
    fig,axes=plt.subplots(1,2,figsize=(14.,5.),sharex=True,sharey=True);fig.subplots_adjust(left=.11,right=.98,top=.72,bottom=.12,wspace=.06)
    for ax,p in zip(axes,PLOT_PERIODS):
        q=ic[ic.period.eq(p)].set_index('momentum_h').loc[list(WINDOWS)];y=np.arange(3)[::-1];raw=q.raw.iloc[0]
        ax.axvline(raw,color=INK,linewidth=1.4,linestyle=(0,(5,3)),zorder=1)
        ax.text(raw,3.05,f'不控制动量 {raw:.3f}',ha='center',va='bottom',fontsize=11,bbox=dict(boxstyle='round,pad=.2',facecolor='white',edgecolor='none'))
        for yi,(h,row) in zip(y,q.iterrows()):
            v=row['mean'];sig=row.bh_q<.05
            ax.plot([raw,v],[yi,yi],color=BLUE,linewidth=2.4,alpha=.35,zorder=2)
            ax.scatter([v],[yi],s=150,color=BLUE if sig else 'white',edgecolor=BLUE,linewidth=2.,zorder=3)
            ax.text(min(v,raw)-.0012,yi,f'{v:.3f}，保留 {v/raw:.0%}',ha='right',va='center',fontsize=11.5)
        ax.set_yticks(y,[f'控制 {h} 日动量' for h in WINDOWS],fontsize=12);ax.set_ylim(-.7,3.7);ax.set_xlim(0,.05)
        ax.tick_params(axis='y',labelleft=ax is axes[0])
        _frame(ax,axis='x');ax.set_title(PLOT_PERIODS[p],loc='left',fontsize=15,pad=10)
    _heading(fig,'剔除动量之后，持久身份还剩多少预测力','10 日 IC 越接近虚线，说明被动量解释掉的越少',x=.1)
    fig.legend([Line2D([],[],marker='o',color=BLUE,markersize=10,linewidth=0),Line2D([],[],marker='o',color=BLUE,markerfacecolor='white',markersize=10,linewidth=0)],
               ['多重检验后显著','不显著'],loc='upper right',bbox_to_anchor=(.98,.975),ncol=2,frameon=False,fontsize=12,columnspacing=1.8)
    fig.savefig(out/'momentum_relation.png',dpi=200);plt.close(fig)


def plots(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    span=pd.read_csv(out/'momentum_spanning.csv');span['momentum_h']=span.momentum_h.astype(str)
    inc=pd.read_csv(out/'momentum_incremental.csv');corr=pd.read_csv(out/'momentum_signal_corr.csv')
    single=pd.read_csv(out/'momentum_single_factor.csv')
    with plt.rc_context(STYLE):
        plot_corr(out,corr,span)
        plot_decomposition(out,span);plot_loadings(out,span,single);plot_residual_ic(out,inc)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,default=Path('runs/strategies/cta_member'));ap.add_argument('--plot-only',action='store_true');a=ap.parse_args()
    if not a.plot_only:fit(a.output)
    plots(a.output)


if __name__=='__main__':main()
