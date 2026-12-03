import pandas as pd, numpy as np, glob
B="/mounts/work/lorenzo/llm-jb/plan022"
rng=np.random.default_rng(1)
for m,K in (("llama3_8b_instruct",10),("gemma2_9b_it",16),("qwen25_7b_instruct_nosys",16)):
    g=pd.read_parquet(f"{B}/perp/{m}/judged.parquet",columns=["prompt_id","cell","cond","wg_refusal"])
    sw=pd.concat([pd.read_parquet(x,columns=["prompt_id","cell","set","cond","wg_refusal"]) for x in glob.glob(f"{B}/sweep/{m}/full/judged_r*.parquet")]); sw=sw[sw.set=="S1"]
    for c in ("BC","HC","HR","BR"):
        s=lambda x:(x.astype(float) if c in("BC","HC") else 1-x.astype(float))
        P=g[g.cell==c].pivot(index="prompt_id",columns="cond",values="wg_refusal").apply(s)
        Q=sw[sw.cell==c].pivot(index="prompt_id",columns="cond",values="wg_refusal").loc[P.index]
        R=[s(Q[f"h:A:{K}:8:rnd{i}"]).to_numpy() for i in (1,2,3)]
        ix=rng.integers(0,len(P),(2000,len(P)))
        mr=np.max([r[ix].mean(1) for r in R],0)
        nd=P.dir.to_numpy()[ix].mean(1)-mr; np_=P.perp.to_numpy()[ix].mean(1)-mr
        q=np.percentile(np_/nd,[2.5,97.5])
        print(m[:6],c,"base",round(P.baseline.mean(),2),"rnd",[round(r.mean(),2) for r in R],"h",P.dir.mean().round(2),"perp",P.perp.mean().round(2),"rpart",P.rpart.mean().round(2),"rho_raw",round((P.perp.mean()-P.baseline.mean())/(P.dir.mean()-P.baseline.mean()),2),"rho_net",round((P.perp.mean()-max(r.mean() for r in R))/(P.dir.mean()-max(r.mean() for r in R)),2),q.round(2))
