import pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
d = pd.read_csv('layers.csv')
C = {'raw': '#257de0', 'perp': '#f47230', 'sym': '#00b894'}
models = ['llama', 'gemma', 'qwen']; names = {'llama': 'Llama-3-8B', 'gemma': 'Gemma-2-9B', 'qwen': 'Qwen2.5-7B'}
cols = [('h', 't_inst'), ('h', 'last'), ('r', 't_inst'), ('r', 'last')]
fig, ax = plt.subplots(3, 4, figsize=(15, 9.5), sharey=True)
for i, m in enumerate(models):
    for j, (v, pos) in enumerate(cols):
        a = ax[i, j]; s = d[(d.model == m) & (d.pos == pos)]
        own, cross = ('harm', 'ref') if v == 'h' else ('ref', 'harm')
        for key, suf in [('raw', ''), ('perp', 'perp'), ('sym', 'L')]:
            a.plot(s.block, s[f'{v}{suf}_{own}'], color=C[key], lw=2)
            a.plot(s.block, s[f'{v}{suf}_{cross}'], color=C[key], lw=2, ls=(0, (3, 2)))
        a.axhline(.5, color='#9c9c9c', lw=1); a.set_ylim(0, 1); a.grid(axis='y', color='#e6e6e6', lw=.8)
        for sp in ['top', 'right']: a.spines[sp].set_visible(False)
        if i == 0:
            a.set_title(('h (harm at fixed refusal)' if v == 'h' else 'r (refusal at fixed harm)') + f'\nposition: {pos}', fontsize=11)
        if j == 0: a.set_ylabel(f'{names[m]}\nheld-out AUROC', fontsize=10)
        if i == 2: a.set_xlabel('block')
from matplotlib.lines import Line2D
H = [Line2D([], [], color=C['raw'], lw=2, label='raw (no orthogonalization)'),
     Line2D([], [], color=C['perp'], lw=2, label='one-way orthogonalized (h⊥r / r⊥h)'),
     Line2D([], [], color=C['sym'], lw=2, label='symmetric (Löwdin pair)'),
     Line2D([], [], color='#444', lw=2, label='solid: own variable'),
     Line2D([], [], color='#444', lw=2, ls=(0, (3, 2)), label='dashed: other variable (ideal ≈ .5)')]
fig.legend(handles=H, loc='lower center', ncol=5, frameon=False, fontsize=10)
fig.suptitle('Layer-wise readability of h and r at each position (directions fitted at that position; pool val split; exploratory)', fontsize=12)
fig.tight_layout(rect=(0, .05, 1, .96)); fig.savefig('auroc_layers.png', dpi=130)
