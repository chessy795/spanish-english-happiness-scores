"""Post-analysis source check against all ten published merged lists."""
from original import *
import zipfile
if __name__=='__main__':
    url=BASE+'data.zip'
    z,sha=fetch(url)
    locked=json.loads((OUT/'sources.json').read_text())
    locked[url]=sha
    save('sources.json',locked)
    result=[]
    with zipfile.ZipFile(z) as corpus:
        for f in corpus.namelist():
            if 'labMTscores-' not in f:
                continue
            lang=f.split('-')[-1].split('.')[0]
            a=np.asarray(corpus.read(f).decode('utf8').splitlines(),dtype=float)
            same=''
            if lang in ('english','spanish'):
                b=readlex(LEX[int(lang=='spanish')])
                score=[float(r[2]) for r in b]
                assert len(a)==len(score)
                same=int(sum(a!=score))
            result.append(dict(language=lang,words=len(a),mean=a.mean(),median=np.median(a),ordered_score_discrepancies_github=same))
    table('merged.csv',sorted(result,key=lambda row:-row['mean']))
