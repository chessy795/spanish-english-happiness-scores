"""Offline independent recalculation of the paired sensitivity results. Needs NumPy only."""
from pathlib import Path
import os,json,csv
for var in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:
    os.environ[var]='1'
import numpy as np
OUT=Path(__file__).resolve().parent
def verify():
    rng=np.random.default_rng(81001)
    rows=[]
    main=json.loads((OUT/'paired.json').read_text(encoding='utf8'))
    for name in ('en','es','news','flores'):
        with np.load(OUT/(name+'_numeric.npz'),allow_pickle=False) as loaded:
            item=dict(loaded)
        if name!='flores':
            assert len(item['raw'])==main[name]['n']
            assert abs(item['raw'].mean()-main[name]['raw'])<1e-10
        for step in ['0','1','2','5','10','20','50','100','type']:
            idx=item['keep_'+step]&item['keep_0']
            day,cluster=np.unique(item['group'][idx],return_inverse=True)
            total=np.bincount(cluster)
            vals={t:item[t][idx] for t in ['raw','own_0','shared_0','rating_0','both_es_0','both_en_0','own_'+step,'shared_'+step]}
            vals['deletion_change']=vals['shared_'+step]-vals['shared_0']
            vals['rating_after']=item['rating_'+step][idx]
            for s in ['0',step]:
                assert np.allclose(item['own_'+s],item['shared_'+s]+item['rating_'+s])
                assert np.allclose(item['shared_'+s],(item['both_es_'+s]+item['both_en_'+s])/2)
            labels=['raw','linked','shared_before','rating_before','use_es','use_en','linked_after','shared_after','change','rating_after']
            v=np.column_stack([vals[s] for s in ['raw','own_0','shared_0','rating_0','both_es_0','both_en_0','own_'+step,'shared_'+step,'deletion_change','rating_after']])
            agg=np.column_stack([np.bincount(cluster,weights=z) for z in v.T])
            m=rng.multinomial(len(day), np.repeat(1/len(day),len(day)),size=2000).astype(float)
            boot=(m@agg)/(m@total)[:,None]
            for key,avg,lo,hi in zip(labels,v.mean(axis=0),*np.quantile(boot,[.025,.975],axis=0)):
                rows.append(dict(corpus=name,drop=step,initial=int(item['input'][0]),screened=len(item['raw']),n=int(idx.sum()),
                                 clusters=len(day),measure=key,mean=avg,lo=lo,hi=hi))
            if step in ('0','2','5','50','type'):
                print(name,step,idx.sum(),np.round(v.mean(axis=0),4),np.quantile(boot[:,8],[.025,.975]).round(4))
    with (OUT/'stress.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
if __name__=='__main__':
    verify()
