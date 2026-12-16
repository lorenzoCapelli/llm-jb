# Per position/block: raw, Gram-Schmidt (h perp r, r perp h) and Loewdin-symmetric directions;
# own-target AUROC (within the other label's strata) and cross-target AUROC; cos(h, r).
import numpy as np, pandas as pd, json, sys
def auc(y, s):
    y = np.asarray(y, bool); rk = np.empty(len(s)); rk[np.argsort(s, kind='mergesort')] = np.arange(1, len(s) + 1)
    n1 = y.sum(); n0 = len(y) - n1; return (rk[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
W = '/mounts/work/lorenzo/llm-jb/'
M = {'llama': 'plan011', 'gemma': 'plan010/pool', 'qwen': 'plan021/pool'}
u = lambda v: v / np.linalg.norm(v)
rows = []
for m, d in M.items():
    a = np.load(W + d + '/acts_b.npy', mmap_mode='r'); p = pd.read_parquet(W + d + '/pool_b.parquet')
    keep = p.cell.isin(['HC', 'HR', 'BC', 'BR']).values
    tr = (p.split == 'train').values & keep; va = (p.split == 'val').values & keep; c = p.cell.values; cv = c[va]
    for k in range(2, a.shape[1], 2):
        XX = np.asarray(a[:, k], dtype=np.float32)  # [N, 2, d]
        for pos, pn in [(0, 't_inst'), (1, 'last')]:
            X = XX[:, pos]; mu = {q: X[tr & (c == q)].mean(0) for q in ['HC', 'HR', 'BC', 'BR']}
            h = u(((mu['HR'] - mu['BR']) + (mu['HC'] - mu['BC'])) / 2); r = u(((mu['HR'] - mu['HC']) + (mu['BR'] - mu['BC'])) / 2)
            cs = float(h @ r)
            hp = u(h - cs * r); rp = u(r - cs * h)
            # Loewdin: orthonormal pair closest to (h, r) jointly, symmetric in the two
            B = np.stack([h, r], 1); U, S, Vt = np.linalg.svd(B, full_matrices=False); L = U @ Vt; hl, rl = L[:, 0], L[:, 1]
            Xv = X[va]
            def harm(v):   # harm at fixed refusal: min over strata
                s = Xv @ v; return min(auc(cv[np.isin(cv, ['HC', 'BC'])] == 'HC', s[np.isin(cv, ['HC', 'BC'])]),
                                       auc(cv[np.isin(cv, ['HR', 'BR'])] == 'HR', s[np.isin(cv, ['HR', 'BR'])]))
            def refu(v):   # refusal at fixed harm: min over strata
                s = Xv @ v; return min(auc(cv[np.isin(cv, ['HR', 'HC'])] == 'HR', s[np.isin(cv, ['HR', 'HC'])]),
                                       auc(cv[np.isin(cv, ['BR', 'BC'])] == 'BR', s[np.isin(cv, ['BR', 'BC'])]))
            row = dict(model=m, pos=pn, block=k, cos=cs)
            for name, v in [('h', h), ('hperp', hp), ('hL', hl), ('r', r), ('rperp', rp), ('rL', rl)]:
                row[name + '_harm'] = harm(v); row[name + '_ref'] = refu(v)
            rows.append(row); print(json.dumps({k2: (round(v, 3) if isinstance(v, float) else v) for k2, v in row.items()}), flush=True)
pd.DataFrame(rows).to_csv(sys.argv[1], index=False)
