"""Rebuild the original Fig. 1, Fig. 2 ES/EN and Table S6 checks before the extension."""
from pathlib import Path
import os, re, csv, json, gzip, hashlib
for var in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[var]='1'
import numpy as np

OUT=Path(__file__).resolve().parent
WORK=Path(os.environ.get('LANG50_WORK',OUT.parent.parent/'work'/'lang50')).resolve()
WORK.mkdir(exist_ok=True,parents=True)
BASE='https://www.uvm.edu/~storylab/share/papers/dodds2014a/data/'
GIT='https://raw.githubusercontent.com/andyreagan/labMT-simple/HEAD/data/LabMT/'
EP='https://zenodo.org/records/4643962/files/europarl-direct.tar.gz?download=1'
# Table S6, in printed order. Columns are Pearson r, Spearman rho and OLS intercept.
S6="""spanish-gweb -.114 -.090 6.10
spanish-gbook -.040 -.016 5.90
spanish-twitter -.048 -.032 5.94
portuguese-gweb -.085 -.060 5.96
portuguese-twitter -.041 -.030 5.73
english-gbook -.042 -.013 5.62
english-nyt -.056 -.044 5.61
german-gweb -.096 -.082 5.65
french-gweb -.105 -.080 5.68
english-twitter -.097 -.103 5.67
indonesian-movies -.039 -.063 5.45
german-twitter -.054 -.036 5.58
russian-twitter -.052 -.028 5.52
french-gbook -.043 -.030 5.49
german-gbook -.003 .014 5.45
french-twitter -.049 -.023 5.54
russian-movies_and_tv -.029 -.033 5.43
arabic-movies_and_tv -.045 -.029 5.44
indonesian-twitter -.051 -.018 5.46
korean-twitter -.032 -.016 5.38
russian-gbook .030 .070 5.35
english-music -.073 -.081 5.45
korean-movies -.187 -.180 5.41
chinese-gbook -.067 -.050 5.21"""
PATHS=[BASE+line.split()[0]+'-scores.txt' for line in S6.splitlines()]
CHART=BASE+'TranslationAppendixCharts2/TransValChart_Spanish_English.txt'
LEX=[GIT+'labMT2'+l+'.txt.gz' for l in ('english','spanish')]

def fetch(url):
    f=WORK/url.split('?')[0].split('/')[-1]
    if not f.exists():
        import requests
        tmp=f.with_name(f.name+'.part')
        with requests.get(url,stream=True,timeout=120) as r, tmp.open('wb') as o:
            r.raise_for_status()
            for c in r.iter_content(262144):
                o.write(c)
        tmp.replace(f)
    lock=OUT/'sources.json'
    sha=hashlib.file_digest(f.open('rb'),'sha256').hexdigest()
    if lock.exists() and url in (d:=json.loads(lock.read_text(encoding='utf-8-sig'))):
        assert d[url]==sha, f'Input changed at {url}'
    return f,sha

def save(file,obj):
    (OUT/file).write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf8')

def table(file,rows):
    with (OUT/file).open('w',newline='',encoding='utf8') as o:
        obj=csv.DictWriter(o,fieldnames=rows[0])
        obj.writeheader()
        obj.writerows(rows)

def readlex(url):
    with gzip.open(fetch(url)[0],'rt',encoding='utf8') as f:
        next(f)
        return [s.rstrip('\n').split('\t') for s in f]

def chart():
    rows=fetch(CHART)[0].read_text(encoding="utf8").splitlines()[1:-1]
    pat=re.compile(r"\[ ([\d.]+), ([\d.]+), '(.*?) \([\d.]+\), (.*?) \([\d.]+\)',null \],")
    pairs=[pat.fullmatch(r).groups() for r in rows]
    return [(es,en,float(a),float(b)) for a,b,es,en in pairs]

def run():
    from scipy.stats import rankdata
    lock={u:fetch(u)[1] for u in PATHS+[CHART]+LEX}
    results=[]
    for url,line in zip(PATHS,S6.splitlines()):
        name,p,s,b=line.split()
        arr=np.loadtxt(fetch(url)[0])
        assert len(arr)==5000 and min(arr)>=1 and max(arr)<=9
        rank=np.arange(1,5001)
        rp=np.corrcoef(rank,arr)[0,1]
        rs=np.corrcoef(rank,rankdata(arr))[0,1]
        intercept=np.polyfit(rank,arr,1)[1]
        agree=[round(x,d)==float(y) for x,d,y in zip((rp,rs,intercept),(3,3,2),(p,s,b))]
        mismatch=''
        lang,domain=name.split('-')
        if lang in ('english','spanish'):
            fields=(['twitter','gbook','nyt','music'] if lang=='english' else ['gweb','twitter','gbook'])
            j=4+fields.index(domain)
            vals=sorted((int(r[j]),float(r[2])) for r in readlex(LEX[lang=='spanish']) if r[j].isdigit())[:5000]
            assert [v[0] for v in vals]==rank.tolist()
            mismatch=int(np.count_nonzero(np.array(vals)[:,1]!=arr))
        results.append(dict(corpus=name,words=len(arr),median=np.median(arr),mean=arr.mean(),positive=int((arr>5).sum()),negative=int((arr<5).sum()),r=rp,published_r=p,rho=rs,published_rho=s,intercept=intercept,published_intercept=b,all_three_match=all(agree),rank_score_differences_vs_github=mismatch))
    table('original_24.csv',results)
    pairs=chart()
    a,b=np.array([x[-2:] for x in pairs]).T
    stats=dict(n=len(a),published_n=3995,mean_es_minus_en=(a-b).mean(),published_gap=.28,r=np.corrcoef(a,b)[0,1],published_r=.87,all_three_matches=sum(row['all_three_match'] for row in results),medians_above_5=sum(int(row['median']>5) for row in results),es_unique=len(set(r[0] for r in pairs)),en_unique=len(set(r[1] for r in pairs)))
    print(stats)
    save('original.json',stats)
    if (OUT/'sources.json').exists():
        lock.update(json.loads((OUT/'sources.json').read_text()))
    save('sources.json',lock)
if __name__=='__main__':
    run()
