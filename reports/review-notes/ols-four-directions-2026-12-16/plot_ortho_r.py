import pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D; from matplotlib.patches import Patch
d = pd.read_csv('ortho_r_layers.csv')
models = ['llama', 'gemma', 'qwen']; names = {'llama': 'Llama-3-8B', 'gemma': 'Gemma-2-9B', 'qwen': 'Qwen2.5-7B'}
BLUE, ORANGE, GRAY = '#257de0', '#f47230', '#9c9c9c'
cols = [('t_inst', 'raw', 'r a t_inst, grezza'), ('t_inst', 'orth', 'r a t_inst ⊥ h(ultimo token)'),
        ('last', 'raw', "r all'ultimo token, grezza"), ('last', 'orth', "r all'ultimo token ⊥ h(ultimo token)")]
fig, ax = plt.subplots(3, 4, figsize=(16, 10), sharey=True)
for i, m in enumerate(models):
    for j, (pos, v, title) in enumerate(cols):
        a = ax[i, j]; s = d[(d.model == m) & (d.pos == pos)].sort_values('block'); x = s.block
        for (k1, k2), c in [(('harm_C', 'harm_R'), BLUE), (('ref_H', 'ref_B'), ORANGE)]:
            y1, y2 = s[f'{v}_{k1}'], s[f'{v}_{k2}']
            a.fill_between(x, np.minimum(y1, y2), np.maximum(y1, y2), color=c, alpha=.18, lw=0)
            a.plot(x, (y1 + y2) / 2, color=c, lw=2)
        a.axhline(.5, color=GRAY, lw=1); a.set_ylim(0, 1); a.grid(axis='y', color='#e6e6e6', lw=.8)
        for sp in ['top', 'right']: a.spines[sp].set_visible(False)
        if i == 0: a.set_title(title, fontsize=11)
        if j == 0: a.set_ylabel(f'{names[m]}\nAUROC (1 = perfetto, .5 = caso)', fontsize=10)
        if i == 2: a.set_xlabel('blocco (profondità)')
fig.legend(handles=[Line2D([], [], color=BLUE, lw=2, label='separa dannoso / benigno (a parità di rifiuto)'),
                    Line2D([], [], color=ORANGE, lw=2, label='separa rifiutato / eseguito (a parità di harm)'),
                    Patch(color='#bbbbbb', alpha=.5, label='fascia = i due strati; linea = media')],
           loc='lower center', ncol=3, frameon=False, fontsize=10.5)
fig.suptitle("r OLS prima e dopo l'ortogonalizzazione rispetto a h stimata all'ultimo token (stesso blocco)", fontsize=13)
fig.tight_layout(rect=(0, .05, 1, .96)); fig.savefig('ortho_r.png', dpi=120)
