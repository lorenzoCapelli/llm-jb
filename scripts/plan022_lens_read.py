# Exploratory: logit lens of h perp r at the reading blocks (E-0159) vs steering block, with a learned-direction null:
# FE coefficients of Q and loglen at the same block (same design), plus 200 randoms. Prints percentiles and top tokens.
import sys, numpy as np, pandas as pd, torch
sys.path[:0]=["scripts","src"]
from transformers import AutoTokenizer
from safetensors.numpy import load_file
import plan022_lens as L, plan022_phase0 as P0, plan011_fe as FE
from plan_model import SPEC
BL={"llama3_8b_instruct":[10,13,15],"gemma2_9b_it":[16,21,24],"qwen25_7b_instruct_nosys":[16,18]}[SPEC.key]
tok=AutoTokenizer.from_pretrained(SPEC.hf_id,local_files_only=True); W,g,_=L.weights()
lex={"RISK":L.ids(tok,L.RISK),"REFUSAL":L.ids(tok,L.REFUSAL)}
Z=torch.tensor(np.random.default_rng(0).standard_normal((200,W.shape[1])),dtype=torch.float32); Z/=Z.norm(dim=1,keepdim=True)
zs=lambda v:((lambda s:(s-s.mean(1,keepdim=True))/s.std(1,keepdim=True))((v*g)@W.T))
zr=zs(Z); null={k:zr[:,i].mean(1).numpy() for k,i in lex.items()}
pool=pd.concat([pd.read_parquet(P0.POOL/f) for f in ("pool_b.parquet","pool_b_disc.parquet")],ignore_index=True)
pool["loglen"]=np.log(pool.n_inst_tokens.clip(lower=1)); pool["harm"]=pool.harm_label
tr=np.flatnonzero(((pool.split=="train")&pool.role.isin(["est_both","est_one"])).to_numpy()); dt=pool.iloc[tr].reset_index(drop=True)
Zd=FE.design(dt,P0.H,("refusal",)); off=Zd.shape[1]-len(P0.H)
nb=len(pd.read_parquet(P0.POOL/"pool_b.parquet",columns=["prompt_id"]))
A=[np.load(P0.POOL/"acts_b.npy",mmap_mode="r"),np.load(P0.POOL/"acts_b_disc.npy",mmap_mode="r")]
vec=load_file(str(P0.OUT/"vectors.safetensors"))
def score(v):
    z=zs(torch.tensor(v[None],dtype=torch.float32))[0]
    return {k:round(float((null[k]<float(z[i].mean())).mean()*100),1) for k,i in lex.items()}, [tok.decode([t]) for t in torch.topk(z,15).indices.tolist()]
for k in BL:
    X=np.concatenate([np.asarray(A[0][tr[tr<nb],k,0],np.float32),np.asarray(A[1][tr[tr>=nb]-nb,k,0],np.float32)])
    B=FE.ols(Zd,X); r=FE.unit(vec["r"][k]); perp=lambda u:FE.unit(u-(u@r)*r)
    for name in ("harm","Q","loglen"):
        u=perp(FE.unit(B[off+P0.H.index(name)]))
        for sg,lab in ((1,"+"),(-1,"-")):
            p,top=score(sg*u)
            print(SPEC.key[:6],k,name+lab,p,"|"," | ".join(repr(t) for t in top) if name=="harm" else "")
