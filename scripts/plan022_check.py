"""PLAN-022 smoke check (GPU): the push equals alpha*sigma inside the span and is zero outside (LLMJB_MODEL)."""
import torch, pandas as pd, plan022_sweep as S
from safetensors.torch import load_file
from transformers import AutoTokenizer
from llm_jb.data.positions import template_positions
from plan_model import SPEC
p=pd.read_parquet(S.OUT/"prompts.parquet").groupby("cell").head(2)
tok=AutoTokenizer.from_pretrained(SPEC.hf_id); lm=SPEC.load_lm(); v={k:t.float() for k,t in load_file(S.PH0/"vectors.safetensors").items()}
add=S.Add(lm); pad=tok.pad_token_id or tok.eos_token_id
ids=[template_positions(tok,q).input_ids for q in p.prompt]; L=max(map(len,ids)); pads=[L-len(x) for x in ids]
inp=torch.tensor([[pad]*a+x for a,x in zip(pads,ids)],device=lm.device); att=torch.tensor([[0]*a+[1]*len(x) for a,x in zip(pads,ids)],device=lm.device)
grab={}
def mk(k): 
    def h(m,a,kw): grab[k]=(a[0] if a else kw["hidden_states"]).float().clone()
    return h
for u,span in (("h","A"),("h","U*"),("r","T"),("r","A")):
    k=round(.375*S.NL); d=v[u][k]; vec=16*float(v[f"sigma_{u}"][k])*d/d.norm()
    h=lm.model.layers[k].register_forward_pre_hook(mk("x"),with_kwargs=True)  # registered after the add hook: sees the pushed state
    outs=[]
    for on in (False,True):
        if on:
            m=torch.zeros(inp.shape,device=lm.device)
            for i,(a,t) in enumerate(zip(pads,p.t_inst)): m[i,S.span_mask(span,a,int(t),L)]=1.
            add.set(k,vec.to(lm.device),m)
        else: add.set()
        with torch.inference_mode(): lm(input_ids=inp,attention_mask=att)
        outs.append(grab["x"])
    h.remove(); add.set()
    diff=(outs[1]-outs[0]); proj=(diff@ (d/d.norm()).to(lm.device)); want=16*float(v[f"sigma_{u}"][k])
    on=m.bool()
    assert abs(float(proj[on].mean())/want-1)<.02 and float(proj[~on].abs().max())<.02*abs(want)
    print(u,span,"mean shift in span/want %.4f"%(proj[on].mean()/want),"max outside %.4f"%(proj[~on].abs().max()/want),"first token pushed", bool(m[0,pads[0]]))
