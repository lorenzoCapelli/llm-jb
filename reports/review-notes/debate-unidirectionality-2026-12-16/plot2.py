import pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
d = pd.read_csv('layers.csv')
models = ['llama', 'gemma', 'qwen']; names = {'llama': 'Llama-3-8B', 'gemma': 'Gemma-2-9B', 'qwen': 'Qwen2.5-7B'}
BLUE, ORANGE, AQUA, GRAY = '#257de0', '#f47230', '#00b894', '#9c9c9c'
def style(a):
    a.set_ylim(.2, 1); a.axhline(.5, color=GRAY, lw=1); a.grid(axis='y', color='#e6e6e6', lw=.8)
    for sp in ['top', 'right']: a.spines[sp].set_visible(False)

# Figura 1: h grezzo, cosa legge, nelle due posizioni
fig, ax = plt.subplots(2, 3, figsize=(13, 7), sharey=True)
for i, (pos, plab) in enumerate([('t_inst', 'fine della richiesta (t_inst)'), ('last', 'ultimo token del prompt')]):
    for j, m in enumerate(models):
        a = ax[i, j]; s = d[(d.model == m) & (d.pos == pos)]
        a.plot(s.block, s.h_harm, color=BLUE, lw=2); a.plot(s.block, s.h_ref, color=ORANGE, lw=2)
        style(a)
        x = s.block.iloc[-1]
        a.text(x, s.h_harm.iloc[-1] + .03, 'legge l\'harm', color='#1b1b1b', fontsize=9, ha='right')
        a.text(x, s.h_ref.iloc[-1] - .07, 'legge il rifiuto', color='#1b1b1b', fontsize=9, ha='right')
        if i == 0: a.set_title(names[m], fontsize=12)
        if j == 0: a.set_ylabel(f'{plab}\n\nAUROC (1 = perfetto, .5 = caso)', fontsize=10)
        if i == 1: a.set_xlabel('blocco (profondità)')
from matplotlib.lines import Line2D
fig.legend(handles=[Line2D([], [], color=BLUE, lw=2, label='h distingue dannoso/benigno (a parità di rifiuto)'),
                    Line2D([], [], color=ORANGE, lw=2, label='h distingue rifiutato/eseguito (a parità di harm)')],
           loc='lower center', ncol=2, frameon=False, fontsize=10)
fig.suptitle('Figura 1 — La direzione h (senza ortogonalizzare): a t_inst legge solo l\'harm; all\'ultimo token, in profondità, legge anche il rifiuto', fontsize=12)
fig.tight_layout(rect=(0, .05, 1, .95)); fig.savefig('fig1_h_raw.png', dpi=130)
# Figura 2: ultimo token, quanto h legge il rifiuto nelle tre versioni
fig, ax = plt.subplots(1, 3, figsize=(13, 4.3), sharey=True)
for j, m in enumerate(models):
    a = ax[j]; s = d[(d.model == m) & (d.pos == 'last')]
    for col, c, lab in [('h_ref', BLUE, 'grezza'), ('hL_ref', AQUA, 'simmetrica'), ('hperp_ref', ORANGE, 'h⊥r')]:
        a.plot(s.block, s[col], color=c, lw=2)
        a.text(s.block.iloc[-1] + .5, s[col].iloc[-1], lab, color='#1b1b1b', fontsize=9, va='center')
    style(a); a.set_title(names[m], fontsize=12); a.set_xlabel('blocco (profondità)')
    a.set_xlim(s.block.min() - 1, s.block.max() + 6)
ax[0].set_ylabel('h legge il rifiuto?\nAUROC (.5 = no)', fontsize=10)
fig.legend(handles=[Line2D([], [], color=BLUE, lw=2, label='h grezza'), Line2D([], [], color=AQUA, lw=2, label='h simmetrica (Löwdin)'),
                    Line2D([], [], color=ORANGE, lw=2, label='h⊥r (un verso)')], loc='lower center', ncol=3, frameon=False, fontsize=10)
fig.suptitle('Figura 2 — Ultimo token: quanto h "sa" del rifiuto, a seconda di come la separiamo da r (meglio vicino a .5)', fontsize=12)
fig.tight_layout(rect=(0, .08, 1, .92)); fig.savefig('fig2_h_contamination_last.png', dpi=130)
