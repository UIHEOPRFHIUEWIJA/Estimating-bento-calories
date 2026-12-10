from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

root = Path(__file__).resolve().parents[2]
df=pd.read_csv(root/'result/final_test/predictions.csv')
df=df[df['split'].eq('test')]
plt.rcParams['font.family']='Microsoft JhengHei'
plt.rcParams['axes.unicode_minus']=False
fig,axes=plt.subplots(1,2,figsize=(10.4,3.6),dpi=180,sharex=True,sharey=True)
for ax,(key,title) in zip(axes,[('nn_direct','直接 NN'),('nn_density_mass','分解 NN')]):
 d=df[df['model'].eq(key)]
 assert len(d)==506
 err=d['pred_calories']-d['true_calories']
 ax.scatter(d['true_calories'],err,s=9,alpha=.27,color='#333333',linewidths=0)
 ax.axhline(0,color='#222222',linewidth=.9)
 ax.axvline(376.5263367,color='#777777',linewidth=.9,linestyle='--')
 ax.set(xlabel='真實熱量（kcal）',title=title)
 ax.grid(axis='y',color='#e3e3e3',linewidth=.6)
 ax.set_axisbelow(True)
 ax.spines[['top','right']].set_visible(False)
axes[0].set_ylabel('預測減真實（kcal）')
fig.tight_layout(pad=1.7)
out=root/'latex/figures/test_nn_residuals.png'
fig.savefig(out,dpi=180,facecolor='white')
plt.close(fig)
print(out)
