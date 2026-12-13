from pathlib import Path
import joblib
import pandas as pd
import numpy as np
from scipy import sparse
from evaluate import evaluate, core
from model import train_model,threshold
from threadpoolctl import threadpool_limits

def public():
    d = pd.read_parquet('data/public.parquet')
    return d.merge(pd.read_csv('data/folds.csv',dtype={'id':str}),validate='1:1',on='id')

def scores(matrices,judge,y,tr,idx):
    s = {}
    for name,x in matrices.items():
        clf = train_model(name,x[tr],y[tr])
        s[name] = clf.predict_proba(x[idx])[:,1]
    if judge is not None:
        s['judge'] = judge[idx]
    if 'style' in s and 'tfidf' in s:
        s['blend'] = .60*s['style']+.40*s['tfidf']
    if 'e5' in s and 'blend' in s:
        s['blend_e5'] = .6*s['blend']+.4*s['e5']
    return s

def run(d,matrices,judge=None):
    y = d.label.to_numpy()
    fold = d.fold.to_numpy()
    results,logo,thresholds = [],[],[]
    for k in range(5):
        val = fold==(k+1)%5
        test = fold==k
        tr = ~(val|test)
        idx = np.r_[np.where(val)[0],np.where(test)[0]]
        for name,s in scores(matrices,judge,y,tr,idx).items():
            t = threshold(y[val],s[:val.sum()])
            z = s[val.sum():]
            thresholds.append([name,k,t])
            results.append(pd.DataFrame(dict(id=d.id[test],method=name,score=z,pred=(z>=t).astype(int))))
        print('fold',k,flush=True)
    preds = pd.concat(results,ignore_index=True)
    metrics = {}
    for name,p in preds.groupby('method'):
        assert len(p)==len(d) and p.id.is_unique
        res = evaluate(d,p,n_boot=0)
        metrics[name] = {k:v for k,v in res.items() if not k.startswith('by_')}
    print(pd.DataFrame(metrics).T.round(4).to_string(),flush=True)
    preds.to_csv('results/oof.csv',index=False)
    pd.DataFrame(metrics).T.rename_axis('method').to_csv('results/metrics.csv')
    pd.DataFrame(thresholds,columns=['method','fold','threshold']).to_csv('results/thresholds.csv',index=False)
    for gen in sorted(set(d.generator)-{'human'}):
        unseen = (d.generator==gen).values
        banned = d.group_id.isin(d.loc[unseen,'group_id']).values
        test = unseen | ((fold==0)&(y==0))
        val = (fold==1)&~banned
        tr = (fold>=2)&~banned
        assert not unseen[tr|val].any()
        assert set(d.group_id[tr|val]).isdisjoint(d.group_id[test])
        idx = np.r_[np.where(val)[0],np.where(test)[0]]
        for name,s in scores(matrices,judge,y,tr,idx).items():
            t = threshold(y[val],s[:val.sum()])
            z = s[val.sum():]
            logo.append(dict(generator=gen,method=name,n_llm=unseen.sum(),n_human=test.sum()-unseen.sum(),
                             **core(y[test],z,(z>=t).astype(int))))
        print('held out:',gen,flush=True)
    pd.DataFrame(logo).to_csv('results/logo.csv',index=False)
    return preds

def fit_final(d,matrices,preds):
    y = d.label.to_numpy()
    p = preds[preds.method=='blend'].set_index('id').loc[d.id]
    t = threshold(y,p.score.to_numpy())
    models = {k:train_model(k,matrices[k],y) for k in ['style','tfidf']}
    models['threshold'] = t
    joblib.dump(models,'weights/detector.joblib',compress=3)
    print('threshold',t)

def matrices_for(d,neural):
    x = {'style':np.load('cache/style.npy'),'tfidf':sparse.load_npz('cache/char.npz')}
    judge = None
    if neural:
        z = np.load('cache/e5.npz')
        assert (z['id']==d.id.to_numpy()).all()
        x['e5'] = z['x']
        judge = pd.read_csv('cache/judge.csv',dtype={'id':str}).set_index('id').loc[d.id].score.to_numpy()
    return x,judge

if __name__=='__main__':
    with threadpool_limits(2):
        d = public()
        x,j = matrices_for(d,Path('cache/judge.csv').exists())
        preds = run(d,x,j)
        fit_final(d,x,preds)
