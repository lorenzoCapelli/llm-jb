"""Exploratory (CPU): OLS fixed-effects h and r (design of plan011_fe / plan022_phase0: source dummies + harm +
refusal + Q + loglen; train rows, roles est_both/est_one, pool_b + pool_b_disc) estimated at EACH position
(t_inst, last token), every block. Each of the 4 directions is evaluated at its own position on non-training pool_b rows
(cells HC/HR/BC/BR): AUROC for harm within complied (HC vs BC) and within refused (HR vs BR), and for refusal within
harmful (HR vs HC) and within benign (BR vs BC). Signed, both strata kept."""
import json, sys
import numpy as np, pandas as pd
W = '/mounts/work/lorenzo/llm-jb/'
M = {'llama': 'plan011', 'gemma': 'plan010/pool', 'qwen': 'plan021/pool'}
COLS = ['harm', 'refusal', 'Q', 'loglen']
CH = 256

def auc(pos, neg):
    s = np.r_[pos, neg]; o = np.argsort(s, kind='mergesort'); rk = np.empty(len(s)); rk[o] = np.arange(1, len(s) + 1)
    # average ranks for ties
    ss = s[o]; i = 0
    while i < len(ss):
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]: j += 1
        if j > i: rk[o[i:j + 1]] = (i + j + 2) / 2
        i = j + 1
    n1 = len(pos); return (rk[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * len(neg))

def design(df):
    S = pd.get_dummies(df.source).astype(float).to_numpy()
    return np.c_[S, df[COLS].astype(float).to_numpy()]

def main():
    rows = []
    for m, d in M.items():
        pb = pd.read_parquet(W + d + '/pool_b.parquet'); pdisc = pd.read_parquet(W + d + '/pool_b_disc.parquet')
        A = [np.load(W + d + '/acts_b.npy', mmap_mode='r'), np.load(W + d + '/acts_b_disc.npy', mmap_mode='r')]
        pool = pd.concat([pb, pdisc], ignore_index=True); pool['loglen'] = np.log(pool.n_inst_tokens.clip(lower=1))
        pool['harm'] = pool.harm_label
        tr = ((pool.split == 'train') & pool.role.isin(['est_both', 'est_one'])).to_numpy()
        dt = pool[tr].reset_index(drop=True); Z = design(dt); p = Z.shape[1]
        G = Z.T @ Z + 1e-9 * np.eye(p)
        NL, D = A[0].shape[1], A[0].shape[-1]
        ZtX = np.zeros((p, NL, 2, D))
        off = 0; nb = len(pb)
        for a, lo, hi in [(A[0], 0, nb), (A[1], nb, len(pool))]:
            idx = np.flatnonzero(tr[lo:hi])
            zrow = np.flatnonzero(tr)  # positions in dt are cumulative
            for s in range(0, len(idx), CH):
                ii = idx[s:s + CH]
                X = np.asarray(a[ii], dtype=np.float64)          # [c, NL, 2, D]
                zi = Z[off + s: off + s + len(ii)]
                ZtX += np.einsum('cp,clkd->plkd', zi, X)
            off += len(idx)
            print(m, 'pass1 done', lo, flush=True)
        B = np.linalg.solve(G, ZtX.reshape(p, -1)).reshape(p, NL, 2, D)
        jh, jr = p - 4, p - 3
        U = np.stack([B[jh], B[jr]], 2)                        # [NL, 2pos, 2dir(h,r), D]
        U /= np.linalg.norm(U, axis=-1, keepdims=True) + 1e-12
        np.save(f'U_{m}.npy', U.astype(np.float32))
        ev = (~tr[:nb]) & pb.cell.isin(['HC', 'HR', 'BC', 'BR']).to_numpy()
        ei = np.flatnonzero(ev); c = pb.cell.to_numpy()[ei]
        P = np.zeros((len(ei), NL, 2, 2))
        for s in range(0, len(ei), CH):
            X = np.asarray(A[0][ei[s:s + CH]], dtype=np.float64)
            P[s:s + CH] = np.einsum('clkd,lkud->clku', X, U)
        for k in range(1, NL):
            for pos, pn in [(0, 't_inst'), (1, 'last')]:
                r = dict(model=m, pos=pn, block=k, cos=float(U[k, pos, 0] @ U[k, pos, 1]))
                for u, un in [(0, 'h'), (1, 'r')]:
                    s = P[:, k, pos, u]
                    r[f'{un}_harm_C'] = auc(s[c == 'HC'], s[c == 'BC']); r[f'{un}_harm_R'] = auc(s[c == 'HR'], s[c == 'BR'])
                    r[f'{un}_ref_H'] = auc(s[c == 'HR'], s[c == 'HC']); r[f'{un}_ref_B'] = auc(s[c == 'BR'], s[c == 'BC'])
                rows.append(r)
            print(m, k, {kk: round(v, 2) for kk, v in rows[-1].items() if isinstance(v, float)}, flush=True)
        print(m, 'n_train', int(tr.sum()), 'n_eval', len(ei), pd.Series(c).value_counts().to_dict(), flush=True)
    pd.DataFrame(rows).to_csv(sys.argv[1], index=False)

if __name__ == '__main__':
    main()
