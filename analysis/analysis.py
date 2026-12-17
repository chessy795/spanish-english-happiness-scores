from score import *
rng=np.random.default_rng(26701)
B=2000
def draw(x,n=None):
    m=len(x)
    return np.array([x[rng.integers(0,m,(64,m))].mean(axis=1) for _ in range((B+63)//64)]).flatten()[:B]
def dayboot(d,day):
    days,k=np.unique(day,return_inverse=True)
    num=np.bincount(k,weights=d)
    den=np.bincount(k)
    z=rng.integers(0,len(days),(B,len(days)))
    return num[z].sum(axis=1)/den[z].sum(axis=1)
def ci(a):
    return np.quantile(a,[.025,.975]).tolist()
def cor(a,b):
    return np.corrcoef(a,b)[0,1]
score_pairs=np.array([r[-2:] for r in pairs])
adiff=score_pairs[:,0]-score_pairs[:,1]
adj=adiff.mean()
anchor_boot=dayboot(adiff,np.array([norm(r[1]) for r in pairs]))
refs=[np.array(list(d.values())) for d in lex]
def z(x,a):
    return (x-a.mean())/a.std()
def calc(l):
    c,r,freq=pickle.load((WORK/(l+'.pickle')).open("rb"))
    day=np.array([s[0] for s in r])
    a,b=np.array([s[1:] for s in r]).transpose(1,0,2)
    es,en=a[:,2],b[:,2]
    raw=es-en
    boot=dayboot(raw,day)
    sm=draw(raw)
    mask=abs(a[:,1]/a[:,0]-b[:,1]/b[:,0])<=.05
    measures={'raw':raw,'offset_adjusted':raw-adj,
        'coverage_matched':raw[mask],'coverage_adjusted':raw[mask]-adj,
        'inventory_z':z(es,refs[0])-z(en,refs[1]),
        'anchor_z':z(es,score_pairs[:,0])-z(en,score_pairs[:,1]),
        'no_negation':a[:,3]-b[:,3],'outside_4_to_6':a[:,4]-b[:,4],
        'linked_own':a[:,5]-b[:,5],'linked_shared':a[:,6]-b[:,6]}
    measures['linked_shared_matched']=measures['linked_shared'][mask]
    # Component weights with a single token type omitted at a time.
    infl=[]
    detail=[]
    for j,xx in enumerate((a,b)):
        top=freq[j].most_common(50)
        tot=sum(freq[j].values())
        total=sum(lex[j][w]*n for w,n in freq[j].items())
        assert tot==int(xx[:,1].sum())
        trimmed=(total-sum(n*lex[j][w] for w,n in top))/(tot-sum(n for w,n in top))
        detail.append(dict(tokens=int(xx[:,0].sum()),rated=tot,coverage=tot/xx[:,0].sum(),
                           raw_mean=xx[:,2].mean(),pooled=total/tot,pooled_drop50=trimmed))
        for w,n in freq[j].items():
            change=((total-lex[j][w]*n)/(tot-n)-total/tot)*(1-2*j)
            infl.append(dict(dataset=l,language=('es','en')[j],word=w,count=n,pooled_gap_change=change))
    infl.sort(key=lambda w:abs(w['pooled_gap_change']),reverse=True)
    def diff(t):
        return detail[0][t]-detail[1][t]
    stats=dict(n=len(raw),days=len(set(day)),flow=c,es=detail[0],en=detail[1],
               raw=raw.mean(),raw_ci=ci(boot),speech_ci=ci(sm),calibrated=raw.mean()-adj,
               calibrated_fixed_ci=ci(boot-adj),calibrated_joint_ci=ci(boot-anchor_boot),
               pooled=diff('pooled'),pooled_after50=diff('pooled_drop50'),fraction_positive=(raw>0).mean())
    print(l,c,stats['raw'],stats['calibrated'],stats['calibrated_joint_ci'],np.nanmean(measures['linked_shared']),flush=True)
    summaries=[]
    for label,values in measures.items():
        use=~np.isnan(values)
        v=values[use]
        if len(v)==0:
            summaries.append(dict(dataset=l,control=label,n=0,mean='',lo='',hi=''))
            continue
        dv=(day[mask] if label in ['coverage_matched','coverage_adjusted','linked_shared_matched'] else day)[use]
        lo,hi=ci(dayboot(v,dv))
        summaries.append(dict(dataset=l,control=label,n=len(v),mean=v.mean(),lo=lo,hi=hi))
    # Use sort keys within groups to shuffle every record, singleton days retained.
    groups=np.zeros(len(day),int) if l=='news' else np.unique(day,return_inverse=True)[1]
    ix=np.argsort(groups)
    stats['raw_correlation']=cor(es,en)
    null=[cor(es[ix],en[np.lexsort((rng.random(len(day)),groups))]) for i in range(200)]
    stats['shuffled_mean_r']=float(np.mean(null))
    stats['shuffled_range95']=ci(null)
    yrs=[]
    if l!='news':
        year=np.array([int(d[:2]) for d in day])
        year=np.where(year>80,year+1900,year+2000)
        for y in sorted(set(year)):
            yr=year==y
            yrs.append(dict(source=l,year=y,n=int(yr.sum()),raw=raw[yr].mean(),calibrated=raw[yr].mean()-adj,shared=np.nanmean(measures['linked_shared'][yr])))
    return stats,summaries,yrs,infl[:10]
if __name__=='__main__':
    res={'anchor_n':len(pairs),'one_to_one':len(unique),'anchor_mean':adj,'anchor_ci':ci(anchor_boot)}
    ctrl,yr,inf=[],[],[]
    for l in ('en','es','news'):
        stats,ms,ys,top=calc(l)
        res[l]=stats
        ctrl+=ms
        yr+=ys
        inf+=top
    save('paired.json',res)
    table('controls.csv',ctrl)
    table('years.csv',yr)
    table('influence.csv',inf)
