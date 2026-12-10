"""复算单位拷入的逐日检查点并重画 CTA 报告图，不形成仓位。

python -m research.member.cta_plots
参数实验的日收益是输入证据；脚本不声称恢复未随文件提供的历史目标权重。
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

ROOT=Path('runs/strategies/cta_member')
PERIODS={'2011–2021':('2011','2021'),'2022–2025':('2022','2025'),'2011–2025':('2011','2025')}
LABELS={'sticky_net':'粘性净多','persist_identity':'持久身份','persist_identity_flow_veto':'身份 + 流量否决','ts_id_breadth_active_10d':'身份分位 + 广度确认'}


def metrics(r):
    r=r.dropna();nav=(1+r).cumprod()
    return dict(days=len(r),net_ann=r.mean()*242,sharpe=r.mean()/r.std()*np.sqrt(242),max_dd=(nav/nav.cummax().clip(lower=1)-1).min())


def rebuild_tables(root):
    d=pd.read_csv(root/'param_sensitivity_daily.csv',parse_dates=['date'])
    rows=[]
    keys=['study','book','tail_share','holding','veto_q']
    for cfg,g in d.groupby(keys,dropna=False):
        g=g.set_index('date').sort_index();assert g.index.is_unique
        for p,(start,end) in PERIODS.items():
            q=g.loc[start:end]
            rows.append(dict(zip(keys,cfg))|dict(period=p,**metrics(q.daily_net),turnover=q.turnover.mean(),gross=q.gross.mean(),fee_bps=2.5))
    pd.DataFrame(rows).to_csv(root/'param_sensitivity.csv',index=False)
    fees=[]
    for book in ['persist_identity_flow_veto','ts_id_breadth_active_10d']:
        g=d[d.study.eq('holding')&d.book.eq(book)&d.holding.eq(10)].set_index('date')
        for cost in [2.5,5.]:
            r=g.daily_net-(cost-2.5)*.0001*g.turnover
            for p in ['2011–2025','2022–2025']:
                start,end=PERIODS[p];fees.append(dict(book=book,fee_bps=cost,period=p,**metrics(r.loc[start:end])))
    pd.DataFrame(fees).to_csv(root/'fee_sensitivity.csv',index=False)


def plots(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial Unicode MS','Microsoft YaHei','Noto Sans CJK SC','SimHei','DejaVu Sans'],'axes.unicode_minus':False,'font.size':9})
    colors=['#315878','#59988F','#CE9A59'];daily=pd.read_csv(root/'momentum_daily_returns.csv',index_col=0,parse_dates=True)
    params=pd.read_csv(root/'param_sensitivity.csv')
    for books,filename,title in [(['sticky_net','persist_identity','persist_identity_flow_veto'],'overview_commodity.png','商品会员持仓截面策略'),(['ts_id_breadth_active_10d'],'overview_timeseries.png','会员持仓时序策略')]:
        fig,axes=plt.subplots(3,1,figsize=(13,9),gridspec_kw={'height_ratios':[2,1,1]})
        for j,b in enumerate(books):
            r=daily[b];nav=(1+r).cumprod();axes[0].plot(nav,label=LABELS[b],color=colors[j]);axes[1].plot(nav/nav.cummax().clip(lower=1)-1,color=colors[j])
            yr=r.groupby(r.index.year).agg(lambda a:(1+a).prod()-1);x=np.arange(len(yr))+(j-(len(books)-1)/2)*.23;axes[2].bar(x,yr,width=.22,color=colors[j],label=LABELS[b])
        axes[0].legend(frameon=False);axes[0].set_ylabel('复利净值');axes[1].set_ylabel('回撤');axes[1].yaxis.set_major_formatter(PercentFormatter(1));axes[2].set_xticks(range(len(yr)),yr.index,rotation=45);axes[2].set_ylabel('年度复利收益');axes[2].yaxis.set_major_formatter(PercentFormatter(1))
        for ax in axes:ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.15)
        fig.suptitle(title+' · 万2.5费用，242日年化');fig.tight_layout();fig.savefig(root/filename,dpi=170);plt.close(fig)
    fig,axes=plt.subplots(2,1,figsize=(12,6))
    a,b=daily.persist_identity_flow_veto,daily.persist_identity
    ratio=(1+a).cumprod()/(1+b).cumprod();axes[0].plot(ratio,color=colors[0]);axes[0].axhline(1,color='#AAA',lw=.8);axes[0].set_ylabel('否决版 / 身份版净值')
    yr=a.groupby(a.index.year).agg(lambda x:(1+x).prod()-1)-b.groupby(b.index.year).agg(lambda x:(1+x).prod()-1)
    axes[1].bar(yr.index,yr,color=colors[1]);axes[1].yaxis.set_major_formatter(PercentFormatter(1));axes[1].set_ylabel('年度复利收益差')
    fig.tight_layout();fig.savefig(root/'veto_increment.png',dpi=170);plt.close(fig)
    for study,param,filename in [('tail','tail_share','sensitivity_tail.png'),('holding','holding','sensitivity_holding.png')]:
        books=['persist_identity','persist_identity_flow_veto']+(['ts_id_breadth_active_10d'] if study=='holding' else [])
        fig,axes=plt.subplots(2,len(books),figsize=(5*len(books),7),squeeze=False)
        for j,b in enumerate(books):
            for k,p in enumerate(list(PERIODS)[:2]):
                q=params[params.study.eq(study)&params.book.eq(b)&params.period.eq(p)].sort_values(param);x=np.arange(len(q))+(k-.5)*.25
                for ax,metric in [(axes[0,j],'net_ann'),(axes[1,j],'sharpe')]:
                    ax.bar(x,q[metric],width=.24,color=colors[k],label=p);ax.set_xticks(range(len(q)),[f'{v:.0%}' if study=='tail' else f'{int(v)}日' for v in q[param]]);ax.spines[['top','right']].set_visible(False)
            axes[0,j].set_title(LABELS[b]);axes[0,j].yaxis.set_major_formatter(PercentFormatter(1));axes[0,j].set_ylabel('算术年化净收益');axes[1,j].set_ylabel('Sharpe')
        axes[0,0].legend(frameon=False);fig.tight_layout();fig.savefig(root/filename,dpi=170);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    for k,p in enumerate(list(PERIODS)[:2]):
        q=params[params.study.eq('joint')&params.holding.eq(10)&params.period.eq(p)].sort_values('veto_q');x=np.arange(len(q))+(k-.5)*.25
        for ax,metric,title in zip(axes,['net_ann','sharpe','max_dd'],['算术年化净收益','Sharpe','最大回撤']):
            ax.bar(x,q[metric],width=.24,color=colors[k],label=p);ax.set_xticks(range(len(q)),[f'{v:.0%}' for v in q.veto_q]);ax.set_title(title)
            if metric!='sharpe':ax.yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].legend(frameon=False);fig.suptitle('持有10日 · 流量否决阈值敏感性（已读样本的描述）');fig.tight_layout();fig.savefig(root/'sensitivity_veto.png',dpi=170);plt.close(fig)
    yearly=pd.read_csv(root/'sector_side_yearly.csv');sectors=['黑色','有色','贵金属','能源化工','农产品'];palette=['#395779','#7198AC','#C3A264','#6D9992','#A7837E']
    fig,axes=plt.subplots(3,5,figsize=(18,10),sharey=True)
    for ax,year in zip(axes.ravel(),range(2011,2026)):
        q=yearly[yearly.year.eq(year)].pivot(index='sector',columns='side',values='contribution').reindex(sectors);x=np.arange(5)
        a,b=q['多头'].to_numpy(),q['空头'].to_numpy();bottom=np.where(a*b>0,a,0)
        ax.bar(x,a,color=palette,alpha=.45);ax.bar(x,b,bottom=bottom,color=palette);ax.axhline(0,color='#AAA',lw=.7);ax.set_xticks(x,sectors,rotation=45,fontsize=8);ax.set_title(f'{year} · 合计 {a.sum()+b.sum():+.1%}');ax.yaxis.set_major_formatter(PercentFormatter(1));ax.spines[['top','right']].set_visible(False)
    fig.suptitle('年度净收益贡献：浅色多头、深色空头；贡献为每日收益相加，与年度复利收益不同',fontsize=13);fig.tight_layout();fig.savefig(root/'sector_side_yearly.png',dpi=170);plt.close(fig)
    symbols=pd.read_csv(root/'symbol_side_total.csv');top=symbols[symbols['多头'].ge(symbols['空头'])].sort_values('多头',ascending=False);bottom=symbols[symbols['多头'].lt(symbols['空头'])].sort_values('空头');q=pd.concat([top,bottom]);y=np.arange(len(q))
    fig,ax=plt.subplots(figsize=(12,16));ax.barh(y-.16,q['多头']*100,height=.3,color=colors[0],label='多头');ax.barh(y+.16,q['空头']*100,height=.3,color=colors[1],label='空头')
    ax.set_yticks(y,[f'{n} ({s})' for n,s in zip(q['name'],q.symbol)],fontsize=8);ax.invert_yaxis();ax.axvline(0,color='#AAA',lw=.8);ax.axhline(len(top)-.5,color='#AAA',ls='--');ax.legend(frameon=False);ax.set_xlabel('累计日净收益贡献 / 百分点');ax.set_title('品种与多空收益贡献 · 2011–2025（每日贡献相加，非复利收益）');ax.spines[['top','right']].set_visible(False)
    fig.tight_layout();fig.savefig(root/'symbol_side_total.png',dpi=160);plt.close(fig)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,default=ROOT);ap.add_argument('--plot-only',action='store_true');args=ap.parse_args()
    if not args.plot_only:rebuild_tables(args.output)
    plots(args.output)


if __name__=='__main__':main()
