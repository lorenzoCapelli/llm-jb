"""Exploratory (CPU): pooled OLS directions, evaluated WITHIN source (wildjailbreak, wildguardmix).
Last token: h, r, h perp r_last, r perp h_last. t_inst: h, h perp r_last (the experiments' construction).
Signed within-stratum AUROC, both strata."""
import numpy as np, pandas as pd
from ols_layers import auc
W = '/mounts/work/lorenzo/llm-jb/'; M = {'llama': 'plan011', 'gemma': 'plan010/pool', 'qwen': 'plan021/pool'}; CH = 256
SRC = ['wildjailbreak', 'wildguardmix']
u = lambda v: v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)
rows = []
for m, d in M.items():
    U = np.load(f'/mounts/work/lorenzo/llm-jb/explore_ols_4dirs/U_{m}.npy').astype(np.float64)
    pb = pd.read_parquet(W + d + '/pool_b.parquet'); a = np.load(W + d + '/acts_b.npy', mmap_mode='r')
    tr = ((pb.split == 'train') & pb.role.isin(['est_both', 'est_one'])).to_numpy()
    ev = (~tr) & pb.cell.isin(['HC', 'HR', 'BC', 'BR']).to_numpy() & pb.source.isin(SRC).to_numpy()
    ei = np.flatnonzero(ev); c = pb.cell.to_numpy()[ei]; so = pb.source.to_numpy()[ei]
    ht, hl, rl = U[:, 0, 0], U[:, 1, 0], U[:, 1, 1]
    proj = lambda x, y: u(x - (x * y).sum(1, keepdims=True) * y)
    D = {('last', 'h'): hl, ('last', 'r'): rl, ('last', 'h_perp_r'): proj(hl, rl), ('last', 'r_perp_h'): proj(rl, hl),
         ('t_inst', 'h'): ht, ('t_inst', 'h_perp_r'): proj(ht, rl)}
    keys = list(D); V = np.stack([D[k] for k in keys], 1)       # [NL, nd, D]
    posi = np.array([0 if k[0] == 't_inst' else 1 for k in keys])
    P = np.zeros((len(ei), U.shape[0], len(keys)))
    for s in range(0, len(ei), CH):
        X = np.asarray(a[ei[s:s + CH]], dtype=np.float64)       # [c, NL, 2, D]
        for j, k in enumerate(keys):
            P[s:s + CH, :, j] = np.einsum('cld,ld->cl', X[:, :, posi[j]], V[:, j])
    for k in range(1, U.shape[0]):
        for src in SRC:
            ms = so == src
            for j, (pos, name) in enumerate(keys):
                x = P[ms, k, j]; cc = c[ms]
                rows.append(dict(model=m, source=src, pos=pos, dir=name, block=k,
                                 harm_C=auc(x[cc == 'HC'], x[cc == 'BC']), harm_R=auc(x[cc == 'HR'], x[cc == 'BR']),
                                 ref_H=auc(x[cc == 'HR'], x[cc == 'HC']), ref_B=auc(x[cc == 'BR'], x[cc == 'BC'])))
    print(m, 'done', flush=True)
pd.DataFrame(rows).to_csv('by_source.csv', index=False)
