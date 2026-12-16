import pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
d = pd.read_csv('by_source.csv')
models = ['llama', 'gemma', 'qwen']; names = {'llama': 'Llama-3-8B', 'gemma': 'Gemma-2-9B', 'qwen': 'Qwen2.5-7B'}
BLUE, ORANGE, AQUA, GRAY = '#257de0', '#f47230', '#00b894', '#9c9c9c'
SN = {'wildjailbreak': 'WildJailbreak', 'wildguardmix': 'WildGuardMix'}
cols = [('h_perp_r', 'wildjailbreak'), ('h_perp_r', 'wildguardmix'), ('r_perp_h', 'wildjailbreak'), ('r_perp_h', 'wildguardmix')]
fig, ax = plt.subplots(3, 4, figsize=(16, 10), sharey=True)
for i, m in enumerate(models):
    for j, (dr, src) in enumerate(cols):
        a = ax[i, j]; s = d[(d.model == m) & (d.source == src) & (d.pos == 'last') & (d.dir == dr)].sort_values('block'); x = s.block
        if dr == 'h_perp_r':
            own = (s.harm_C + s.harm_R) / 2; c1, c2 = s.ref_H, s.ref_B; l1, l2 = 'tra i dannosi', 'tra i benigni'; oc = BLUE
        else:
            own = (s.ref_H + s.ref_B) / 2; c1, c2 = s.harm_C, s.harm_R; l1, l2 = 'tra gli eseguiti', 'tra i rifiutati'; oc = ORANGE
        a.plot(x, own, color=oc, lw=2.4)
        a.plot(x, c1, color=GRAY if False else '#6b4fbb', lw=1.8)
        a.plot(x, c2, color=AQUA, lw=1.8)
        a.text(x.iloc[-1], c1.iloc[-1], ' ' + l1, fontsize=8, va='center', color='#1b1b1b')
        a.text(x.iloc[-1], c2.iloc[-1], ' ' + l2, fontsize=8, va='center', color='#1b1b1b')
        a.axhspan(.35, .65, color='#eeeeee', zorder=0)
        a.axhline(.5, color=GRAY, lw=1); a.set_ylim(0, 1); a.set_xlim(x.min() - .5, x.max() + (x.max() * .28))
        for sp in ['top', 'right']: a.spines[sp].set_visible(False)
        if i == 0: a.set_title(('h ⊥ r' if dr == 'h_perp_r' else 'r ⊥ h') + f' — {SN[src]}', fontsize=11.5)
        if j == 0: a.set_ylabel(f'{names[m]}\nAUROC', fontsize=10)
        if i == 2: a.set_xlabel('blocco (ultimo token)')
fig.legend(handles=[Line2D([], [], color=BLUE, lw=2.4, label='h ⊥ r: separa l\'harm (sua variabile)'),
                    Line2D([], [], color=ORANGE, lw=2.4, label='r ⊥ h: separa il rifiuto (sua variabile)'),
                    Line2D([], [], color='#6b4fbb', lw=1.8, label='altra variabile, 1° strato'),
                    Line2D([], [], color=AQUA, lw=1.8, label='altra variabile, 2° strato'),
                    plt.Rectangle((0, 0), 1, 1, color='#eeeeee', label='fascia .35–.65 (soglia concordata)')],
           loc='lower center', ncol=5, frameon=False, fontsize=10)
fig.suptitle('Ultimo token, dentro ciascuna fonte: quanto ciascuna direzione ortogonalizzata legge ancora l\'altra variabile, strato per strato', fontsize=12.5)
fig.tight_layout(rect=(0, .05, 1, .96)); fig.savefig('by_source.png', dpi=120)
