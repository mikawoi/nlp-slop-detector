import pandas as pd
import numpy as np
import json,time,subprocess,sys
from pathlib import Path
from tempfile import TemporaryDirectory

def call(*args):
    subprocess.run([sys.executable,*args],check=True)

def validate(path,ids):
    p = pd.read_csv(path,dtype={'id':str},keep_default_na=False)
    assert list(p)==['id','score','pred'] and p.id.tolist()==ids
    assert np.isfinite(p.score).all() and p.pred.isin([0,1]).all()
    return p

def run():
    Path("data/predictions").mkdir(parents=True, exist_ok=True)
    call('predict.py','--input','data/official/sample_input.jsonl','--output','data/predictions/sample.csv')
    validate('data/predictions/sample.csv',[json.loads(s)['id'] for s in open('data/official/sample_input.jsonl')])
    d = pd.read_parquet('data/official/public.parquet')
    with TemporaryDirectory() as tmp:
        f = Path(tmp)/'input.jsonl'
        d[['id','text']].to_json(f,orient='records',lines=True,force_ascii=False)
        sample = d.sample(n=3000,random_state=42)
        bench = Path(tmp)/'bench.jsonl'
        sample[['id','text']].to_json(bench,orient='records',lines=True,force_ascii=False)
        start = time.perf_counter()
        call('predict.py','--input',bench,'--output',Path(tmp)/'bench.csv')
        print('3000 docs, seconds:',round(time.perf_counter()-start,2),flush=True)
        validate(Path(tmp)/'bench.csv', sample.id.tolist())
        start = time.perf_counter()
        call('predict.py','--input',f,'--output','data/predictions/full.csv')
        print('public, seconds:',round(time.perf_counter()-start,2),flush=True)
        a = validate('data/predictions/full.csv',d.id.tolist())
        call('predict.py','--input',f,'--output',Path(tmp)/'second.csv')
        b = validate(Path(tmp)/'second.csv',d.id.tolist())
        assert (a.pred==b.pred).all() and (a.score-b.score).abs().max()<=1e-3
        print('Max difference:',(a.score-b.score).abs().max())
        items = ['','   ','я','🎉','Hello\n','Hello','ц'*650000,('a'*649999)+'!']
        ids = ['000'+str(i) for i in range(len(items))]
        f.write_text(''.join(json.dumps(dict(id=i,text=s))+'\n' for i,s in zip(ids,items)))
        call('predict.py','--input',f,'--output',Path(tmp)/'edge.csv')
        p = validate(Path(tmp)/'edge.csv',ids)
        assert abs(p.score[4]-p.score[5])<1e-8
        print('Edge cases:',len(p))
    call('src/official/evaluate.py','--labels','data/official/public.parquet','--predictions','data/predictions/full.csv','--n_boot','0')
    p = pd.read_csv('data/predictions/oof.csv',dtype={'id':str})
    p[p.method=='blend'][['id','score','pred']].to_csv('data/predictions/oof_blend.csv',index=False)
    call('src/official/evaluate.py','--labels','data/official/public.parquet','--predictions','data/predictions/oof_blend.csv','--n_boot','0')
if __name__=='__main__': run()
