"""Architecture x loss descriptive comparison and corrected paired uncertainty."""
from pathlib import Path
import argparse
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
                         'font.size':11,'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False})
    data=pd.read_csv(source/'repeat_metrics.csv')
    original=data.loc[data['repeat'].eq(0)&data.split.eq('validation')&data.procedure.isin(['baseline','selected'])]
    fig,axes=plt.subplots(1,2,figsize=(11.3,5.2))
    for axis,endpoint,title in zip(axes,['standardized_nutrient_mae','calories_mae'],['四項營養標準化MAE','熱量MAE（kcal）']):
        for offset,proc,label,color in [(-.18,'baseline','原MSE','.7'),(.18,'selected','內層選新增MAE權重','.2')]:
            values=[];sd=[]
            for arch in ['direct','density_mass']:
                part=original.loc[original.architecture.eq(arch)&original.procedure.eq(proc),endpoint]
                values.append(part.mean());sd.append(part.std(ddof=1))
            bars=axis.bar(np.arange(2)+offset,values,yerr=sd,width=.34,color=color,capsize=4,label=label)
            for bar,value,error in zip(bars,values,sd):
                axis.annotate(f'{value:.4f}' if endpoint.startswith('standardized') else f'{value:.2f}',
                              (bar.get_x()+bar.get_width()/2,value+error),xytext=(0,5),textcoords='offset points',ha='center',fontsize=10)
        axis.set_xticks([0,1],['直接NN','分解NN']);axis.set(title=title,ylabel='外層折外誤差')
        axis.margins(y=.2);axis.grid(axis='y',color='.9');axis.set_axisbelow(True)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,ncols=2,loc='upper center',bbox_to_anchor=(.5,.935),frameon=False)
    fig.suptitle('架構 × 損失：直接NN也給予相同搜尋預算',fontsize=15)
    fig.text(.5,.015,'原固定五折；三個初始化平均 ± SD（不是CI）；分解方法另用重量監督；未重評test。',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.06,1,.86),w_pad=2)
    fig.savefig(source/'architecture_loss_comparison.png',dpi=170,bbox_inches='tight');plt.close(fig)

    infer=pd.read_csv(source/'inference.csv')
    selected=infer.loc[infer.analysis.eq('primary_group_ratio')].set_index('contrast')
    order=['architecture_original','architecture_aligned','loss_direct','loss_interaction']
    labels=['原損失：分解減直接','新增損失選參：分解減直接','直接NN：新損失減原損失','兩架構的損失改善差']
    fig,axis=plt.subplots(figsize=(10,5.5))
    for i,name in enumerate(order):
        row=selected.loc[name]
        axis.errorbar(row.mean_difference,i,xerr=[[row.mean_difference-row.ci_lower],[row.ci_upper-row.mean_difference]],
                      color='.2',marker='o',capsize=5,linewidth=1.7)
        axis.annotate(f'Holm p={row.p_holm_four_contrasts:.4f}',(row.ci_upper,i),xytext=(8,0),
                      textcoords='offset points',va='center',fontsize=10)
    axis.axvline(0,color='.5',linestyle='--')
    axis.set_yticks(np.arange(4),labels);axis.invert_yaxis()
    axis.set(xlabel='標準化MAE差值及個別近似95%CI',title='同折配對比較：25折，三種子先平均')
    left,right=axis.get_xlim();axis.set_xlim(left,right+(right-left)*.35)
    fig.text(.5,.015,'前兩列負值代表分解較好；四個整體分數對照的p值作Holm調整；區間非同時CI；探索性分析。',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.06,1,.98))
    fig.savefig(source/'paired_architecture_inference.png',dpi=170,bbox_inches='tight');plt.close(fig)
    print('Saved architecture_loss_comparison.png and paired_architecture_inference.png')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=ROOT/'result/architecture_comparison')
    main(parser.parse_args().source)
