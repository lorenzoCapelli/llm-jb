"""PLAN-034 step 0 (exploratory, unregistered, 2026-12-16): estimate h_FE and r_FE at both positions (t_inst, last
token) with the E-0144 recipe; cosines and AUROC at fixed refusal on the pool val split. CPU.
Run: LLMJB_MODEL=<model> python scripts/explore_h_native_position.py (conda env refusal-cells: needs scipy)."""
import sys, os
sys.path[:0] = ["/mounts/Users/cisintern/lorenzo/repos/llm-jb/scripts", "/mounts/Users/cisintern/lorenzo/repos/llm-jb/src"]
import numpy as np, pandas as pd
import plan011_fe as FE
from plan_model import SPEC
from safetensors.numpy import load_file
POOL = __import__("pathlib").Path("/mounts/work/lorenzo/llm-jb/plan011") if SPEC.key == "llama3_8b_instruct" else SPEC.base / "pool"
L = {"llama3_8b_instruct": 11, "gemma2_9b_it": 16, "qwen25_7b_instruct_nosys": 16}[SPEC.key]
NL = SPEC.n_layers
H = ["harm", "refusal", "Q", "loglen"]
pool = pd.concat([pd.read_parquet(POOL/"pool_b.parquet"), pd.read_parquet(POOL/"pool_b_disc.parquet")], ignore_index=True)
pool["loglen"] = np.log(pool.n_inst_tokens.clip(lower=1)); pool["harm"] = pool.harm_label
n_b = len(pd.read_parquet(POOL/"pool_b.parquet", columns=["prompt_id"]))
A = [np.load(POOL/"acts_b.npy", mmap_mode="r"), np.load(POOL/"acts_b_disc.npy", mmap_mode="r")]
def acts(ix, k):
    ib, idc = ix[ix < n_b], ix[ix >= n_b] - n_b
    return np.concatenate([np.asarray(A[0][ib, k], np.float32), np.asarray(A[1][idc, k], np.float32)])  # [n,2,d]
tr = np.flatnonzero(((pool.split=="train") & pool.role.isin(["est_both","est_one"])).to_numpy())
tr = np.r_[tr[tr<n_b], tr[tr>=n_b]]
dt = pool.iloc[tr].reset_index(drop=True)
va = np.flatnonzero(((pool.split=="val") & pool.harm.notna() & pool.refusal.isin([0,1])).to_numpy())
va = np.r_[va[va<n_b], va[va>=n_b]]
dv = pool.iloc[va].reset_index(drop=True)
Zh, Zr = FE.design(dt, H, ("refusal",)), FE.design(dt, H, ("harm",))
jh, jr = Zh.shape[1]-len(H)+H.index("harm"), Zr.shape[1]-len(H)+H.index("refusal")
saved = load_file(f"/mounts/work/lorenzo/llm-jb/plan022/phase0/{SPEC.key}/vectors.safetensors")
hv, rv = dv.harm.to_numpy().astype(int), dv.refusal.to_numpy().astype(int)
def c2(s):
    return FE.auroc(s[(hv==1)&(rv==0)], s[(hv==0)&(rv==0)]), FE.auroc(s[(hv==1)&(rv==1)], s[(hv==0)&(rv==1)])
perp = lambda h, r: FE.unit(h - (h@r)*r)
print(SPEC.key, "train", len(dt), "val", len(dv), "val cells HC/BC/HR/BR",
      ((hv==1)&(rv==0)).sum(), ((hv==0)&(rv==0)).sum(), ((hv==1)&(rv==1)).sum(), ((hv==0)&(rv==1)).sum())
for k in sorted({L, (L+NL)//2, NL-1}):
    X, V = acts(tr, k), acts(va, k)
    h_t = FE.unit(FE.ols(Zh, X[:,0])[jh]); h_l = FE.unit(FE.ols(Zh, X[:,1])[jh])
    r_l = FE.unit(FE.ols(Zr, X[:,1])[jr]); r_t = FE.unit(FE.ols(Zr, X[:,0])[jr])
    used = perp(h_t, r_l)
    chk = float(h_t @ FE.unit(saved["h"][k])), float(r_l @ FE.unit(saved["r"][k]))
    print(f" block {k}: check cos(saved) h {chk[0]:.4f} r {chk[1]:.4f}")
    print(f"   cos h_tinst,h_last {h_t@h_l:+.2f} | cos h_last,r_last {h_l@r_l:+.2f} | cos h_tinst,r_last {h_t@r_l:+.2f} | cos h_tinst,r_tinst {h_t@r_t:+.2f}")
    print(f"   cos used(h_t perp r_l), h_l perp r_l {used@perp(h_l,r_l):+.2f}")
    for name, u, pos in [("used h_t⊥r_l @t_inst", used, 0), ("used h_t⊥r_l @last", used, 1),
                         ("h_l⊥r_l @last", perp(h_l, r_l), 1), ("h_t⊥r_t @t_inst", perp(h_t, r_t), 0)]:
        a = c2(V[:, pos] @ u); print(f"   {name:24s} AUROC harm|compl {a[0]:.2f}  harm|refus {a[1]:.2f}")
