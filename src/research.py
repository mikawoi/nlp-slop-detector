from pathlib import Path
import joblib,re
import pandas as pd
import numpy as np
from src.official.evaluate import core,evaluate
from src.model import train_model,features,threshold
from src.train import public,matrices_for
from src.model import predict
from threadpoolctl import threadpool_limits

def paired(d):
    rows = pd.concat([pd.read_parquet(p) for p in sorted(Path('data/cache').glob('*Instruct.parquet'))])
    rows = rows.merge(d[['id','group_id','fold','label','url']],left_on='source_id',right_on='id',validate='m:1')
    def alphabet(s):
        ru = len(re.findall('[а-яё]',s.lower()))
        en = len(re.findall('[a-z]',s.lower()))
        return 'ru' if ru>en else 'en'
    rows['same_language'] = rows.text.map(alphabet)==rows.lang
    rows['copy'] = rows.source.str.lower()==rows.text.str.lower()
    rows['split'] = rows.fold.map({0:'test',1:'val',2:'train',3:'train',4:'train'})
    rows['accepted'] = rows.same_language & ~rows['copy'] & rows.text.str.len().ge(120)
    rows.to_parquet('data/processed/generations.parquet',index=False)
    p = rows[rows.accepted & ~rows.kind.isin(['attack','edit'])].copy().drop_duplicates('text')
    p['human'] = [a.source[len(a.prompt.split('\n\n',1)[1]):].strip() if a.kind=='continue' else a.source for a in p.itertuples()]
    p['pair_len'] = np.minimum(p.human.str.len(),p.text.str.len())
    for col in ['human','text']:
        p[col] = [s[:n] for s,n in zip(p[col],p.pair_len)]
    p = p[p.human!=p.text].drop_duplicates('text')
    p = p.rename(columns={'label':'source_label','text':'generated'})
    p.to_parquet('data/processed/pairs.parquet',index=False)
    print(p.groupby(['generator','lang','split']).size().unstack(fill_value=0))
    return p,rows

def pair_experiment(p):
    a = pd.concat([p[['split','source_id','group_id',c]].rename(columns={c:'text'}).assign(label=i)
                   for i,c in enumerate(['human','generated'])],ignore_index=True)
    a = a.drop_duplicates('text').reset_index(drop=True)
    assert a.groupby('group_id').split.nunique().max()==1
    a.to_parquet('data/processed/paired_corpus.parquet',index=False)
    tr,va,te = (a.split==k for k in ['train','val','test'])
    x,y = features(a.text),a.label.to_numpy()
    m = train_model('style',x[tr],y[tr])
    s = m.predict_proba(x)[:,1]
    t = threshold(y[va],s[va])
    row = dict(n_train=tr.sum(),n_val=va.sum(),n_test=te.sum(),**core(y[te],s[te],(s[te]>=t).astype(int)))
    pd.DataFrame([row]).to_csv('reports/training/pair_train.csv',index=False)
    print('train / val / test:',tr.sum(),va.sum(),te.sum())
    print('PR-AUC:',round(row['pr_auc'],3),'F1:',round(row['f1'],3))

def attacks(d,rows):
    xs,_ = matrices_for(d,False)
    limits = pd.read_csv('reports/training/thresholds.csv').query("method=='blend'").set_index('fold').threshold
    out = []
    for k,b in rows[rows.same_language & rows.text.str.len().ge(80)].groupby('fold'):
        tr = ~d.fold.isin([k,(k+1)%5])
        m = {name:train_model(name,x[tr.values],d.label[tr]) for name,x in xs.items()}
        b = b.copy()
        b['before'] = predict(m,b.source)
        b['after'] = predict(m,b.text)
        equal = np.minimum(b.source.str.len(),b.text.str.len())
        b['before_equal'] = predict(m,[s[:n] for s,n in zip(b.source,equal)])
        b['after_equal'] = predict(m,[s[:n] for s,n in zip(b.text,equal)])
        b['before_pred'] = (b.before>=limits[k]).astype(int)
        b['after_pred'] = (b.after>=limits[k]).astype(int)
        out.append(b)
    z = pd.concat(out)
    z[['source_id','generator','kind','lang','before','after','before_pred','after_pred','before_equal','after_equal','copy']].to_csv('data/predictions/attacks.csv',index=False)
    summary = z.groupby('kind').agg(n=('source_id','size'),sources=('source_id','nunique'),copies=('copy','sum'),
                  before=('before','mean'),after=('after','mean'),before_rate=('before_pred','mean'),after_rate=('after_pred','mean'))
    print(summary.round(3))
    summary.to_csv('reports/robustness/attack_summary.csv')

def confounds(d,o):
    from sklearn.linear_model import LogisticRegression
    z = np.load('data/cache/e5.npz')['x']
    a = d.merge(o[o.method=='blend'],on='id',validate='1:1')
    a['header'] = a.text.str.contains(r'(?m)^#{1,6} ')
    a['list'] = a.text.str.contains(r'(?m)^\s*(?:[-*•] |\d+[.)] )')
    a['bold'] = a.text.str.contains(r'\*\*')
    a['loglen'] = np.log1p(a.length)
    a['ru'] = (a.lang=='ru').astype(int)
    a['en'] = (a.lang=='en').astype(int)
    x = a[['loglen','header','list','bold','ru','en']].to_numpy(float)
    a['conf'] = 0.
    for k in range(5):
        tr = ~a.fold.isin([k,(k+1)%5])
        te = a.fold==k
        a.loc[te,'conf'] = LogisticRegression(max_iter=500).fit(x[tr],a.label[tr]).predict_proba(x[te])[:,1]
    pairs = []
    for _,g in a.groupby(['lang','header','list','bold']):
        h = g[g.label==0].index.to_numpy()
        llm = g[g.label==1].index.to_numpy()
        if not len(h) or not len(llm):continue
        sim = z[llm]@z[h].T
        ratio = a.length.values[llm,None]/a.length.values[None,h]
        i,j = np.where((ratio>=1/1.15)&(ratio<=1.15))
        used = set()
        for ix in np.argsort(-sim[i,j]):
            u,v = llm[i[ix]],h[j[ix]]
            if u in used or v in used: continue
            used.update([u,v])
            pairs.append((u,v,float(sim[i[ix],j[ix]])))
    pd.DataFrame([(a.id[i],a.id[j],s) for i,j,s in pairs],columns=['llm','human','cos']).to_csv('data/predictions/matched.csv',index=False)
    from sklearn.metrics import roc_auc_score,average_precision_score
    b = a.loc[[i for u,v,_ in pairs for i in (u,v)]]
    stats = []
    for name,g in [('public',a),('matched',b)]:
        for c in ['conf','score']:
            stats.append([name,c,len(g),roc_auc_score(g.label,g[c]),average_precision_score(g.label,g[c])])
    pd.DataFrame(stats,columns='set model n roc_auc pr_auc'.split()).to_csv('reports/training/confounds.csv',index=False)

def slices(d,o):
    out = []
    for name,p in o.groupby('method'):
        stats = evaluate(d,p,n_boot=0)
        for key in ['by_lang','by_length','by_generator']:
            for k,v in stats[key].items(): out.append(dict(method=name,group=key,slice=k,**v))
    pd.DataFrame(out).to_csv('reports/robustness/slices.csv',index=False)
    ext = pd.read_parquet('data/cache/external.parquet')
    m = joblib.load('weights/detector.joblib')
    ext['score'] = predict(m,ext.text)
    ext['pred'] = (ext.score>=m['threshold']).astype(int)
    ext.groupby('source').agg(n=('pred','size'),flagged=('pred','sum'),rate=('pred','mean')).to_csv('reports/robustness/external.csv')
    a = d.merge(o[o.method=='blend'])
    masks = {'forum':a.url.str.contains('forum|reddit|stackexchange|stackoverflow|quora',case=False),
             'code':a.text.str.contains(r'(?i)def \w+\(|function\s+\w+\(|#include |import \w+|</?\w+>|[a-z]+::\w+')}
    parts = []
    for name,mask in masks.items():
        b = a[mask]
        parts.append(dict(group=name,n=len(b),n_llm=b.label.sum(),**core(b.label.values,b.score.values,b.pred.values)))
    pd.DataFrame(parts).to_csv('reports/robustness/domains.csv',index=False)

if __name__=='__main__':
    with threadpool_limits(2):
        d = public()
        o = pd.read_csv('data/predictions/oof.csv',dtype={'id':str})
        p,rows = paired(d)
        pair_experiment(p)
        attacks(d,rows)
        slices(d,o)
        confounds(d,o)
