import numpy as np, pandas as pd, json, sys
def roc_auc_score(y,s):
    y=np.asarray(y,bool); rk=np.empty(len(s)); rk[np.argsort(s,kind='mergesort')]=np.arange(1,len(s)+1); n1=y.sum(); n0=len(y)-n1
    return (rk[y].sum()-n1*(n1+1)/2)/(n1*n0)
W='/mounts/work/lorenzo/llm-jb/'
M={'llama':'plan011','gemma':'plan010/pool','qwen':'plan021/pool'}
out={}
for m,d in M.items():
    meta=json.load(open(W+d+'/acts_b.json')); a=np.load(W+d+'/acts_b.npy',mmap_mode='r')
    p=pd.read_parquet(W+d+'/pool_b.parquet'); keep=p.cell.isin(['HC','HR','BC','BR']).values
    tr=(p.split=='train').values&keep; va=(p.split=='val').values&keep
    c=p.cell.values; NL=meta['shape'][1]
    for pos,pn in [(0,'t_inst'),(1,'last')]:
        for k in range(2,NL,2):
            X=np.asarray(a[:,k,pos,:],dtype=np.float32)
            mu={q:X[tr&(c==q)].mean(0) for q in ['HC','HR','BC','BR']}
            h=((mu['HR']-mu['BR'])+(mu['HC']-mu['BC']))/2; r=((mu['HR']-mu['HC'])+(mu['BR']-mu['BC']))/2
            h/=np.linalg.norm(h); r/=np.linalg.norm(r)
            hp=h-(h@r)*r; hp/=np.linalg.norm(hp)
            def auc(v,pos_c,neg_c):
                s=X[va]@v; cc=c[va]; sel=np.isin(cc,[pos_c,neg_c]); return roc_auc_score(cc[sel]==pos_c,s[sel])
            res=dict(h_C=auc(hp,'HC','BC'),h_R=auc(hp,'HR','BR'),r_H=auc(r,'HR','HC'),r_B=auc(r,'BR','BC'),cos=float(h@r))
            out[(m,pn,k)]=res
            print(m,pn,k,' '.join(f'{x}={y:.2f}' for x,y in res.items()),flush=True)
json.dump({f'{a}|{b}|{c}':v for (a,b,c),v in out.items()},open(sys.argv[1],'w'),indent=0)
