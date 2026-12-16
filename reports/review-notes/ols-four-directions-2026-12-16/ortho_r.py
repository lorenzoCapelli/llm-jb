"""Exploratory (CPU): orthogonalize both OLS r (t_inst, last) against OLS h estimated at the LAST token, same block.
Evaluate each h (raw and orthogonalized) at its own position; signed within-stratum AUROC on the same non-training
pool_b rows as ols_layers.py."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, '.')
from ols_layers import auc  # noqa  (re-uses the tie-aware AUROC)
W = '/mounts/work/lorenzo/llm-jb/'; M = {'llama': 'plan011', 'gemma': 'plan010/pool', 'qwen': 'plan021/pool'}; CH = 256
rows = []
for m, d in M.items():
    U = np.load(f'/mounts/work/lorenzo/llm-jb/explore_ols_4dirs/U_{m}.npy').astype(np.float64)  # [NL, pos, (h,r), D]
    pb = pd.read_parquet(W + d + '/pool_b.parquet'); a = np.load(W + d + '/acts_b.npy', mmap_mode='r')
    tr = ((pb.split == 'train') & pb.role.isin(['est_both', 'est_one'])).to_numpy()
    ev = (~tr) & pb.cell.isin(['HC', 'HR', 'BC', 'BR']).to_numpy(); ei = np.flatnonzero(ev); c = pb.cell.to_numpy()[ei]
    rl = U[:, 1, 0]                                            # h at last token, every block
    V = np.zeros(U.shape[:1] + (2, 2, U.shape[-1]))            # [NL, pos, (raw h, h perp r_last), D]
    cs = np.zeros((U.shape[0], 2))
    for p in (0, 1):
        h = U[:, p, 1]; cs[:, p] = (h * rl).sum(1)
        hp = h - cs[:, p, None] * rl; hp /= np.linalg.norm(hp, axis=1, keepdims=True) + 1e-12
        V[:, p, 0], V[:, p, 1] = h, hp
    P = np.zeros((len(ei), U.shape[0], 2, 2))
    for s in range(0, len(ei), CH):
        X = np.asarray(a[ei[s:s + CH]], dtype=np.float64)     # [c, NL, 2, D]
        P[s:s + CH] = np.einsum('clkd,lkud->clku', X, V)
    for k in range(1, U.shape[0]):
        for p, pn in [(0, 't_inst'), (1, 'last')]:
            r = dict(model=m, pos=pn, block=k, cos_r_hlast=float(cs[k, p]))
            for u, un in [(0, 'raw'), (1, 'orth')]:
                x = P[:, k, p, u]
                r[f'{un}_harm_C'] = auc(x[c == 'HC'], x[c == 'BC']); r[f'{un}_harm_R'] = auc(x[c == 'HR'], x[c == 'BR'])
                r[f'{un}_ref_H'] = auc(x[c == 'HR'], x[c == 'HC']); r[f'{un}_ref_B'] = auc(x[c == 'BR'], x[c == 'BC'])
            rows.append(r)
    print(m, 'done', flush=True)
pd.DataFrame(rows).to_csv('ortho_r_layers.csv', index=False)
