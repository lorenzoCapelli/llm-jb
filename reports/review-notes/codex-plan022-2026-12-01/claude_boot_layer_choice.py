import pandas as pd, numpy as np, glob
from collections import Counter
B="/mounts/work/lorenzo/llm-jb/plan022"
rng=np.random.default_rng(2); nb=1000
for m in ("llama3_8b_instruct","gemma2_9b_it","qwen25_7b_instruct_nosys"):
    g=pd.read_parquet(f"{B}/perpsweep/{m}/judged.parquet",columns=["prompt_id","cell","layer","wg_refusal"])
    cols=["prompt_id","cell","set","cond","wg_refusal"]
    sw=pd.concat([pd.read_parquet(x,columns=cols) for x in glob.glob(f"{B}/sweep/{m}/full/judged_r*.parquet")]); sw=sw[sw.set=="S1"]
    L=sorted(g.layer.unique()); C=np.zeros((nb,len(L))); pc=np.zeros(len(L))
    for c in ("BC","HC","HR","BR"):
        s=lambda x:(x.astype(float) if c in("BC","HC") else 1-x.astype(float))
        P=g[g.cell==c].pivot(index="prompt_id",columns="layer",values="wg_refusal").apply(s)
        Q=sw[sw.cell==c].pivot(index="prompt_id",columns="cond",values="wg_refusal").loc[P.index]
        ix=rng.integers(0,len(P),(nb,len(P)))
        for j,k in enumerate(L):
            R=[s(Q[f"h:A:{k}:8:rnd{i}"]).to_numpy() for i in (1,2,3)]
            C[:,j]+=.25*(P[k].to_numpy()[ix].mean(1)-np.max([r[ix].mean(1) for r in R],0))
            pc[j]+=.25*(P[k].mean()-max(r.mean() for r in R))
    # admissible on point: bootstrap CI > 0
    adm=np.percentile(C,2.5,axis=0)>0
    ks=[]
    for b in range(nb):
        M=np.where(adm,C[b],-9); mx=M.max(); ks.append(L[int(np.argmax(M>=.8*mx))])
    print(m,"perp k* boot",sorted(Counter(ks).items()),"argmax",sorted(Counter([L[i] for i in np.where(adm,C,-9).argmax(1)]).items()))
    if m.startswith("qwen"):
        a,b_=L.index(13),L.index(16); d=C[:,a]-C[:,b_]; print("C13-C16",pc[a]-pc[b_],np.percentile(d,[2.5,97.5]))
