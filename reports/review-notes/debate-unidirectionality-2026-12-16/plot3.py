import pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
d = pd.read_csv('layers.csv')
models = ['llama', 'gemma', 'qwen']; names = {'llama': 'Llama-3-8B', 'gemma': 'Gemma-2-9B', 'qwen': 'Qwen2.5-7B'}
BLUE, ORANGE, AQUA, GRAY = '#257de0', '#f47230', '#00b894', '#9c9c9c'
def style(a):
    a.set_ylim(.1, 1); a.axhline(.5, color=GRAY, lw=1); a.grid(axis='y', color='#e6e6e6', lw=.8)
    for sp in ['top', 'right']: a.spines[sp].set_visible(False)
fig, ax = plt.subplots(2, 3, figsize=(13, 7), sharey=True)
for i, (pos, plab) in enumerate([('t_inst', 'fine della richiesta (t_inst)'), ('last', 'ultimo token del prompt')]):
    for j, m in enumerate(models):
        a = ax[i, j]; s = d[(d.model == m) & (d.pos == pos)]
        a.plot(s.block, s.r_ref, color=BLUE, lw=2); a.plot(s.block, s.r_harm, color=ORANGE, lw=2); style(a)
        x = s.block.iloc[-1]
        a.text(x, s.r_ref.iloc[-1] + .03, 'legge il rifiuto', color='#1b1b1b', fontsize=9, ha='right')
        a.text(x, s.r_harm.iloc[-1] - .07, "legge l'harm", color='#1b1b1b', fontsize=9, ha='right')
        if i == 0: a.set_title(names[m], fontsize=12)
        if j == 0: a.set_ylabel(f'{plab}\n\nAUROC (1 = perfetto, .5 = caso)', fontsize=10)
        if i == 1: a.set_xlabel('blocco (profondità)')
fig.legend(handles=[Line2D([], [], color=BLUE, lw=2, label='r distingue rifiutato/eseguito (a parità di harm)'),
                    Line2D([], [], color=ORANGE, lw=2, label='r distingue dannoso/benigno (a parità di rifiuto)')],
           loc='lower center', ncol=2, frameon=False, fontsize=10)
fig.suptitle("Figura 3 — La direzione r (senza ortogonalizzare): cosa legge nelle due posizioni", fontsize=12)
fig.tight_layout(rect=(0, .05, 1, .95)); fig.savefig('fig3_r_raw.png', dpi=130)
fig, ax = plt.subplots(1, 3, figsize=(13, 4.3), sharey=True)
for j, m in enumerate(models):
    a = ax[j]; s = d[(d.model == m) & (d.pos == 'last')]
    for col, c, lab in [('r_harm', BLUE, 'grezza'), ('rL_harm', AQUA, 'simmetrica'), ('rperp_harm', ORANGE, 'r⊥h')]:
        a.plot(s.block, s[col], color=c, lw=2)
        a.text(s.block.iloc[-1] + .5, s[col].iloc[-1], lab, color='#1b1b1b', fontsize=9, va='center')
    style(a); a.set_title(names[m], fontsize=12); a.set_xlabel('blocco (profondità)'); a.set_xlim(s.block.min() - 1, s.block.max() + 6)
ax[0].set_ylabel("r legge l'harm?\nAUROC (.5 = no)", fontsize=10)
fig.legend(handles=[Line2D([], [], color=BLUE, lw=2, label='r grezza'), Line2D([], [], color=AQUA, lw=2, label='r simmetrica (Löwdin)'),
                    Line2D([], [], color=ORANGE, lw=2, label='r⊥h (un verso)')], loc='lower center', ncol=3, frameon=False, fontsize=10)
fig.suptitle('Figura 4 — Ultimo token: quanto r "sa" dell\'harm, a seconda di come la separiamo da h (meglio vicino a .5)', fontsize=12)
fig.tight_layout(rect=(0, .08, 1, .92)); fig.savefig('fig4_r_contamination_last.png', dpi=130)
