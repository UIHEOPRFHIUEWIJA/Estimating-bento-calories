"""Visualize controlled loss weights and exploratory corrected paired intervals."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]

def main(source):
    font=Path('C:/Windows/Fonts/msjh.ttc')
    plt.rcParams.update({'font.family':FontProperties(fname=str(font)).get_name() if font.exists() else 'Noto Sans CJK TC',
                         'axes.unicode_minus':False,'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    data=pd.read_csv(source/'repeat_metrics.csv')
    controlled=data.loc[data.repeat.eq(0)&data.procedure.str.startswith('lambda_')].copy()
    controlled['weight']=controlled.procedure.str.replace('lambda_','',regex=False).astype(float)
    fig,axes=plt.subplots(1,2,figsize=(11.5,4.8))
    for axis,metric,title in zip(axes,['standardized_nutrient_mae','calories_mae'],['四項營養整體分數','熱量誤差']):
        for split,color,label in [('train','.65','訓練'),('validation','.15','外層折外')]:
            part=controlled.loc[controlled.split.eq(split)].groupby('weight')[metric].agg(['mean','std']).sort_index()
            x=np.arange(len(part))
            axis.errorbar(x,part['mean'],yerr=part['std'],marker='o',color=color,capsize=4,label=label)
            axis.set_xticks(x,[f'{v:g}' for v in part.index])
        axis.set(xlabel='新增整餐營養損失權重 λ',title=title,
                 ylabel='標準化 MAE' if metric.startswith('standardized') else 'MAE（kcal）')
        axis.grid(axis='y',color='.9',linewidth=.6);axis.set_axisbelow(True);axis.legend(frameon=False)
    fig.suptitle('固定架構下的損失權重對照',fontsize=15)
    fig.text(.5,.015,'原固定五折；三個初始化平均 ± SD（不是信賴區間）；各候選輪數由內層決定；test 未重評。',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.06,1,.94),w_pad=2)
    fig.savefig(source/'weight_comparison.png',dpi=170,bbox_inches='tight');plt.close(fig)

    paired=pd.read_csv(source/'paired_differences.csv')
    primary=paired.loc[paired.metric.eq('standardized_nutrient_mae')]
    inference=pd.read_csv(source/'inference.csv')
    intervals=inference.loc[inference.metric.eq('standardized_nutrient_mae')].set_index('analysis')
    analyses=['primary_group_ratio','row_ratio_sensitivity','randomized_repeats_only']
    labels=['群組比例修正（主要）','影像比例修正（敏感度）','只用隨機重分折（敏感度）']
    fig,(left,right)=plt.subplots(1,2,figsize=(12,5),gridspec_kw={'width_ratios':[1,1.25]})
    for repeat,part in primary.groupby('repeat'):
        left.scatter(np.full(len(part),repeat),part.difference,color='.3',s=25,alpha=.7)
        left.plot([repeat-.15,repeat+.15],[part.difference.mean()]*2,color='.05',linewidth=2)
    left.axhline(0,color='.5',linestyle='--',linewidth=1)
    left.set(xticks=np.arange(5),xlabel='外層切分重複編號',ylabel='新程序減基準：標準化 MAE',title='同折配對差，種子先平均')
    for i,analysis in enumerate(analyses):
        row=intervals.loc[analysis]
        right.errorbar(row.mean_difference,i,xerr=[[row.mean_difference-row.ci_lower],[row.ci_upper-row.mean_difference]],
                       color='.15',marker='o',capsize=5,linewidth=1.7)
    right.axvline(0,color='.5',linestyle='--',linewidth=1)
    right.set_yticks(np.arange(3),labels);right.invert_yaxis()
    right.set(xlabel='差值及近似 95% 信賴區間',title='處理訓練集重疊的近似修正')
    fig.suptitle('內層選參程序 vs 原分解 NN：探索性配對推論',fontsize=14)
    fig.text(.5,.015,'負值較好；每點是一個外層折，不把三個種子當獨立樣本。修正為近似方法，無獨立測試確認。',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.06,1,.93),w_pad=3)
    fig.savefig(source/'paired_inference.png',dpi=170,bbox_inches='tight');plt.close(fig)

    chosen=data.loc[data.repeat.eq(0)&data.split.eq('validation')&data.procedure.isin(['baseline','selected'])]
    fig,axes=plt.subplots(2,2,figsize=(9.5,7))
    for axis,metric,title in zip(axes.flat,['calories_mae','fat_g_mae','carb_g_mae','protein_g_mae'],
                               ['熱量（kcal）','脂肪（g）','碳水化合物（g）','蛋白質（g）']):
        part=chosen.groupby('procedure')[metric].agg(['mean','std']).loc[['baseline','selected']]
        bars=axis.bar([0,1],part['mean'],yerr=part['std'],color=['.7','.2'],capsize=4)
        for bar,value,sd in zip(bars,part['mean'],part['std']):
            axis.text(bar.get_x()+bar.get_width()/2,value+sd+.02*part['mean'].max(),f'{value:.2f}',ha='center')
        axis.set_xticks([0,1],['原分解 NN','內層選 λ 程序']);axis.set(title=title,ylabel='折外 MAE')
        axis.set_ylim(0,(part['mean']+part['std']).max()*1.2)
        axis.grid(axis='y',color='.9');axis.set_axisbelow(True)
    fig.suptitle('各營養項目是否一同改善？',fontsize=15)
    fig.text(.5,.015,'原固定五折；三個初始化平均 ± SD；完整揭露單項退步，不只報平均分數。',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.05,1,.94),w_pad=2,h_pad=2)
    fig.savefig(source/'nutrient_comparison.png',dpi=170,bbox_inches='tight');plt.close(fig)
    print('Saved weight_comparison.png, paired_inference.png, nutrient_comparison.png')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=ROOT/'result/loss_alignment')
    main(parser.parse_args().source)
