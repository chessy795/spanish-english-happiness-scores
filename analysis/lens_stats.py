from original import *
rows=[]
for name in ['en','es','news','flores']:
    v=np.load(OUT/(name+'_extremes.npz'))['counts']
    sums=v.sum(axis=0)
    base=np.load(OUT/(name+'_numeric.npz'))
    d=base['group']
    for cutoff in (1,5):
        keep=(v[:,:2]>=cutoff).all(axis=1)
        delta=v[keep,2]/v[keep,0]-v[keep,3]/v[keep,1]
        day,idx=np.unique(d[keep],return_inverse=True)
        count=np.bincount(idx)
        z=np.bincount(idx,weights=delta)
        samples=np.random.default_rng(55263).integers(0,len(day),(2000,len(day)))
        lo,hi=np.quantile(z[samples].sum(axis=1)/count[samples].sum(axis=1),[.025,.975])
        rows.append(dict(corpus=name,rated_min=cutoff,n=int(keep.sum()),raw_same_records=base['raw'][keep].mean(),
                         es_tokens=int(sums[0]),en_tokens=int(sums[1]),total_pool=sums[2]/sums[0]-sums[3]/sums[1],
                         gap=delta.mean(),lo=lo,hi=hi))
table('extremes.csv',rows)
