"""PLAN-034 step 0 (exploratory, unregistered, 2026-12-16): C2-style AUROC of h perp r at t_inst vs last token on the
E-0199 reserve reads (EST rows). CPU. Run: python scripts/explore_hp_lasttok_auroc.py (env with pandas)."""
import numpy as np, pandas as pd
rankdata=lambda x: pd.Series(x).rank().to_numpy()
W="/mounts/work/lorenzo/llm-jb"
BLOCK={"llama3_8b_instruct":11,"gemma2_9b_it":16,"qwen25_7b_instruct_nosys":16}
def auc(p,n):
    x=np.r_[p,n]; r=rankdata(x); return (r[:len(p)].sum()-len(p)*(len(p)+1)/2)/(len(p)*len(n))
for m,l in BLOCK.items():
    z=np.load(f"{W}/plan032/reads/{m}/proj.npz",allow_pickle=True); P=z["proj"]
    c2=pd.read_parquet(f"{W}/plan025/wp6/{m}/full/c2_proj.parquet").set_index("prompt_id").loc[z["prompt_id"]].reset_index()
    est=(c2["set"]=="EST").to_numpy(); cell=c2.cell.to_numpy()
    NL=P.shape[1]
    print(m, "start block", l, "n_EST", est.sum(), dict(zip(*np.unique(cell[est],return_counts=True))))
    for b in sorted(set([l, l+4, l+8, NL-1])):
        if b>=NL: continue
        row=[]
        for pos,name in [(0,"t_inst"),(1,"last")]:
            h=P[:,b,pos,1]
            a1=auc(h[est&(cell=="HC")],h[est&(cell=="BC")]); a2=auc(h[est&(cell=="HR")],h[est&(cell=="BR")])
            row.append(f"{name}: compl {a1:.2f} refus {a2:.2f}")
        print(f"  block {b:2d}  "+" | ".join(row))
