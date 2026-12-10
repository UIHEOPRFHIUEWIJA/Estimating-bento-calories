from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

root = Path(__file__).resolve().parents[2]
df = pd.read_csv(root / 'data/processed/manifest.csv')
train = df.loc[df['split'].eq('train')].copy()
assert len(train) == 2753
assert 'dish_1560974769' not in set(train['dish_id'])

plt.rcParams['font.family'] = 'Microsoft JhengHei'
plt.rcParams['axes.unicode_minus'] = False
fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.65), dpi=180)
fig.set_facecolor('white')

ax = axes[0]
ax.hist(train['calories'], bins=38, color='#777777', edgecolor='white', linewidth=.45)
ax.axvline(train['calories'].median(), color='#222222', linewidth=1.2, linestyle='--')
ax.text(train['calories'].median()+15, ax.get_ylim()[1]*.82,
        f'中位數 {train["calories"].median():.0f}', fontsize=9)
ax.set(xlabel='整餐熱量（kcal）', ylabel='餐點數', title='(a) 熱量分布')

ax = axes[1]
ax.scatter(train['mass_g'], train['calories'], s=8, alpha=.24, color='#333333', linewidths=0)
ax.set(xlabel='整餐重量（g）', ylabel='整餐熱量（kcal）', title='(b) 重量與熱量')
for ax in axes:
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='y', color='#e2e2e2', linewidth=.6)
    ax.set_axisbelow(True)
fig.tight_layout(pad=1.6)
out = root / 'latex/figures/data_eda.png'
fig.savefig(out, dpi=180, facecolor='white')
plt.close(fig)
print(out)
