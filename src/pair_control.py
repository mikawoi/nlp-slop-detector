"""Дополнительная проверка на одном ответе для каждого исходника."""
import re
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits
from src.official.evaluate import core
from src.model import features, threshold, train_model

def markers(text):
    return [int(bool(re.search(p,text))) for p in
            [r'(?m)^#{1,6} ',r'(?m)^\s*(?:[-*•] |\d+[.)] )',r'\*\*']]

def plain(s):
    s = re.sub(r'(?m)^\s*(?:#{1,6}|[-*•]|\d+[.)])\s+', '', s)
    s = re.sub(r'[*#_]+', '', s)
    return ' '.join(s.split())

def control():
    pairs = pd.read_parquet('data/processed/pairs.parquet')
    print('Заголовки, списки, жирный шрифт на всех парах')
    for col in ['human','generated']:
        print(col,np.array(pairs[col].map(markers).tolist()).sum(axis=0))
    p = pairs.sort_values(['source_id','generator']).sample(frac=1,random_state=42)
    p = p.drop_duplicates('group_id').reset_index(drop=True)
    cv = StratifiedKFold(5,shuffle=True,random_state=42)
    for k,(_,test) in enumerate(cv.split(p,p.lang)):
        p.loc[test,'cv'] = k
    rows = []
    for r in p.itertuples():
        a,b = plain(r.human),plain(r.generated)
        # Обрезаю оба фрагмента внутри текста, чтобы не выдать конец ответа.
        n = min(len(a),len(b))-10
        assert n>0
        while n and (a[n-1].isspace() or b[n-1].isspace()):
            n -= 1
        assert n>0
        for label,text in enumerate([a[:n],b[:n]]):
            rows.append([r.source_id,r.group_id,r.kind,r.generator,r.lang,int(r.cv),label,text])
    d = pd.DataFrame(rows,columns='source_id group_id kind generator lang cv label text'.split())
    assert d.text.str.lower().is_unique
    assert (d.groupby('group_id').cv.nunique()==1).all()
    assert d.groupby('group_id').label.sum().eq(1).all()
    d['split'] = np.select([d.cv==0,d.cv==1],['test','val'],default='train')
    d.to_parquet('data/processed/controlled.parquet',index=False)
    print(pd.crosstab(d.split,d.lang))
    print(d[d.label==1].generator.value_counts())
    raw = p.set_index('group_id')
    old = [raw.loc[r.group_id,'generated' if r.label else 'human'] for r in d.itertuples()]
    def basic(texts):
        return np.array([[np.log1p(len(t)),int(lang=='ru'),*markers(t)] for t,lang in zip(texts,d.lang)])
    x = basic(d.text)
    assert np.array_equal(x[::2],x[1::2])
    y = d.label.to_numpy()
    res = []
    for name,v in [('format_before',basic(old)),('format_after',x),('style_after',features(d.text))]:
        s = np.zeros(len(y))
        pred = np.zeros(len(y),dtype=int)
        for k in range(5):
            test = d.cv==k
            val = d.cv==(k+1)%5
            train = ~(test|val)
            if name=='style_after':
                model = train_model('style',v[train],y[train])
            else:
                model = LogisticRegression(max_iter=500).fit(v[train],y[train])
            t = threshold(y[val],model.predict_proba(v[val])[:,1])
            s[test] = model.predict_proba(v[test])[:,1]
            pred[test] = s[test]>=t
        for lang in ['all','ru','en']:
            m = np.ones(len(d),dtype=bool) if lang=='all' else d.lang==lang
            res.append(dict(method=name,lang=lang,n=m.sum(),**core(y[m],s[m],pred[m])))
    table = pd.DataFrame(res)
    table.to_csv('reports/training/pair_control.csv',index=False)
    print(table.round(3).to_string(index=False))

if __name__=='__main__':
    with threadpool_limits(2):
        control()
