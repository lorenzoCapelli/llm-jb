import pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D; from matplotlib.patches import Patch
o = pd.read_csv('ortho_layers.csv'); r = pd.read_csv('ols_layers.csv')
models = ['llama', 'gemma', 'qwen']; names = {'llama': 'Llama-3-8B', 'gemma': 'Gemma-2-9B', 'qwen': 'Qwen2.5-7B'}
BLUE, ORANGE, GRAY = '#257de0', '#f47230', '#9c9c9c'
fig, ax = plt.subplots(3, 2, figsize=(12, 10), sharey=True)
for i, m in enumerate(models):
    so = o[(o.model == m) & (o.pos == 'last')].sort_values('block')
    sr = r[(r.model == m) & (r.pos == 'last')].sort_values('block')
    panels = [(so, 'orth_harm_C', 'orth_harm_R', 'orth_ref_H', 'orth_ref_B', 'h ⊥ r  (ultimo token)'),
              (sr, 'r_harm_C', 'r_harm_R', 'r_ref_H', 'r_ref_B', 'r  (ultimo token, grezza)')]
    for j, (s, hc, hr, rh, rb, title) in enumerate(panels):
        a = ax[i, j]; x = s.block
        for (k1, k2), c in [((hc, hr), BLUE), ((rh, rb), ORANGE)]:
            a.fill_between(x, np.minimum(s[k1], s[k2]), np.maximum(s[k1], s[k2]), color=c, alpha=.18, lw=0)
            a.plot(x, (s[k1] + s[k2]) / 2, color=c, lw=2)
        a.axhline(.5, color=GRAY, lw=1); a.set_ylim(0, 1); a.grid(axis='y', color='#e6e6e6', lw=.8)
        for sp in ['top', 'right']: a.spines[sp].set_visible(False)
        if i == 0: a.set_title(title, fontsize=12)
        if j == 0: a.set_ylabel(f'{names[m]}\nAUROC (1 = perfetto, .5 = caso)', fontsize=10)
        if i == 2: a.set_xlabel('blocco (profondità)')
fig.legend(handles=[Line2D([], [], color=BLUE, lw=2, label='separa dannoso / benigno (a parità di rifiuto)'),
                    Line2D([], [], color=ORANGE, lw=2, label='separa rifiutato / eseguito (a parità di harm)'),
                    Patch(color='#bbbbbb', alpha=.5, label='fascia = i due strati; linea = media')],
           loc='lower center', ncol=3, frameon=False, fontsize=10)
fig.suptitle("Coppia all'ultimo token: h ⊥ r e r (OLS, stesso blocco), tutte le fonti", fontsize=13)
fig.tight_layout(rect=(0, .05, 1, .96)); fig.savefig('pair_last.png', dpi=120)
