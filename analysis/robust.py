"""Post-plan stress tests. Only the FLORES five-pair test was fixed before that corpus was examined."""
from score import *
HF='https://huggingface.co/datasets/DGME/FLORES-200/resolve/main/'
def flores():
    ds=defaultdict(lambda:[[],[]])
    lock=json.loads((OUT/'sources.json').read_text())
    for split in ['dev','devtest']:
        meta=[]
        for t in ['metadata_'+split+'.tsv',split+'/spa_Latn.'+split,split+'/eng_Latn.'+split]:
            path,lock[HF+t]=fetch(HF+t)
            meta.append(path.read_text(encoding='utf-8-sig').splitlines())
        for k,es,en in zip(meta[0][1:],meta[1],meta[2],strict=True):
            key=k.split('\t')[0]
            ds[key][0]+=words(es)
            ds[key][1]+=words(en)
    save('sources.json',lock)
    yield from ds.items()

def linked():
    _,_,freq=pickle.load((WORK/'en.pickle').open('rb'))
    valid=[(norm(es),norm(en),s,e) for es,en,s,e in unique if tok.fullmatch(norm(es)) and tok.fullmatch(norm(en))]
    valid.sort(key=lambda p:-(freq[0][p[0]]+freq[1][p[1]]))
    return valid

def rebuild(l,valid):
    from scipy.sparse import csr_matrix,save_npz
    keys=[{p[j]:i for i,p in enumerate(valid)} for j in [0,1]]
    units=[]
    rows,cols,counts=[],[],[]
    dates=[]
    dates_map={}
    c=Counter()
    for k,(a,b) in (flores() if l=='flores' else reads(l,c)):
        c['input']+=1
        if not b or not .5<=len(a)/len(b)<=2:
            continue
        marks=[]
        for j,w in enumerate([a,b]):
            v=[lex[j][t] for t in w if t in lex[j]]
            if len(v)<20:
                break
            marks.append((len(w),len(v),sum(v)/len(v)))
        if len(marks)!=2:
            continue
        if l in ('en','es'):
            dates.append(int(k.replace('-','')))
        else:
            dates.append(dates_map.setdefault(k,len(dates_map)))
        for j,w in enumerate([a,b]):
            key=keys[j]
            cnt=Counter(key[t] for t in w if t in key)
            rows.extend([len(units)*2+j]*len(cnt))
            cols.extend(cnt.keys())
            counts.extend(cnt.values())
        units.append(marks)
    raw=np.array(units)
    c['retained']=len(raw)
    if l!='flores':
        _,earlier,_=pickle.load((WORK/(l+'.pickle')).open('rb'))
        assert np.array_equal(raw,np.array([r[1:] for r in earlier])[:,:,:3])
    m=csr_matrix((counts,(rows,cols)),shape=(2*len(units),len(valid)),dtype=np.int32)
    save_npz(WORK/(l+'_counts.npz'),m)
    np.savez_compressed(WORK/(l+'_base.npz'),raw=raw,day=dates,inputs=[c['input']])
    print(l,c,flush=True)
if __name__=='__main__':
    valid=linked()
    print(len(valid),valid[:5],flush=True)
    for l in ('flores','news','es','en'):
        rebuild(l,valid)
