import pandas as pd
import numpy as np
from scipy.stats import norm
from threadpoolctl import threadpool_limits
from src.train import public
from src.model import features,char_counts,train_model,threshold
from src.model import predict

def wilson(x,n):
    z = norm.ppf(1-.05/6)
    p = x/n
    w = 1+z*z/n
    a = (p+z*z/(2*n))/w
    b = z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/w
    return max(0,a-b),min(1,a+b)

def estimate(q,fpr,tpr):
    return float(np.clip((q-fpr)/(tpr-fpr),0,1))

def interval(hit,n,fp,neg,tp,pos):
    q0,q1 = wilson(hit,n)
    f0,f1 = wilson(fp,neg)
    t0,t1 = wilson(tp,pos)
    if t0<=f1: return 0.,1.
    return estimate(q0,f1,t1),estimate(q1,f0,t0)

def make_shares(cc,cal,save=True):
    rows,counts = [],[]
    for lang,a in cc.groupby('lang'):
        h = cal[(cal.lang==lang)&(cal.label==0)]
        g = cal[(cal.lang==lang)&(cal.label==1)]
        fp,tp = int(h.pred.sum()),int(g.pred.sum())
        fpr,tpr = fp/len(h),tp/len(g)
        assert tpr>fpr
        counts.append([lang,fp,len(h),tp,len(g),fpr,tpr])
        top = a.domain.value_counts().head(10).index
        for year,b in a.groupby('year'):
            for domain,part in [('ALL',b),*list(b[b.domain.isin(top)].groupby('domain'))]:
                n = len(part)
                hit = int(part.pred.sum())
                q = hit/n
                lo,hi = interval(hit,n,fp,len(h),tp,len(g))
                rows.append([year,lang,domain,n,q,estimate(q,fpr,tpr),lo,hi])
    if save:
        pd.DataFrame(counts,columns='lang fp neg tp pos fpr tpr'.split()).to_csv('reports/prevalence/calibration.csv',index=False)
    return pd.DataFrame(rows,columns='year lang domain n_docs raw_share corrected_share ci_low ci_high'.split())

def initial(d,cc):
    def plain(s):
        return s.str.strip().str[:2500].str.replace(r'(?m)^#{1,6}\s*','',regex=True).str.replace('**','',regex=False).str.replace(r'\s+',' ',regex=True)
    mask = (d.length>=500)&d.lang.isin(['en','ru'])
    a = d[mask].reset_index(drop=True).copy()
    a.text = plain(a.text)
    cc = cc.copy().reset_index(drop=True)
    cc.text = plain(cc.text)
    tr = a.fold>=2
    va = a.fold==1
    cal = a[a.fold==0].copy()
    m = {name:train_model(name,f(a.text[tr]),a.label[tr]) for name,f in
         [('style',features),('tfidf',char_counts)]}
    s = predict(m,a.text[va])
    t = threshold(a.label[va],s)
    print('CC threshold:',t)
    cal['pred'] = (predict(m,cal.text)>=t).astype(int)
    cc['pred'] = (np.concatenate([predict(m,cc.text.iloc[i:i+200]) for i in range(0,len(cc),200)])>=t).astype(int)
    cc[['id','lang','year','domain','pred']].to_parquet('data/predictions/cc_pred.parquet',index=False)
    cal[['id','label','lang','pred']].to_csv('data/predictions/cal_pred.csv',index=False)
    res = make_shares(cc,cal)
    res.to_csv('reports/prevalence/cc_public_only.csv',index=False)
    from shutil import copyfile
    copyfile('reports/prevalence/calibration.csv','reports/prevalence/first_calibration.csv')
    print(res[res.domain=='ALL'].round(3).to_string(index=False))
    return res


def topic(text):
    import re
    patterns = {
        'health':r'health|medicin|doctor|clinic|patient|болезн|медицин|врач|лечени|пациент',
        'tech':r'software|computer|internet|smartphone|windows|android|компьютер|интернет|программ|смартфон',
        'sport':r'sport|football|league|player|champion|спорт|футбол|матч|игрок|чемпион',
        'politics':r'government|president|election|politic|президент|правительств|выборы|политик|министр',
        'finance':r'bank|invest|financ|economic|market|банк|кредит|рынк|инвест|финанс|экономик',
        'education':r'school|student|university|education|школ|обучен|образовани|студент|университет',
        'travel':r'travel|hotel|flight|touris|туризм|турист|гостиниц|отел[ьяе]|путешеств',
        'culture':r'music|movie|film|artist|book|музык|фильм|искусств|книг|театр',
        'food':r'recipe|cook|food|restaurant|рецепт|продукт|приготов|блюд|ресторан',
        'other':r'(?!)'}
    counts = {k:len(re.findall(p,text.lower())) for k,p in patterns.items()}
    return max(counts,key=counts.get) if max(counts.values()) else 'other'

def study_cc(d,cc):
    # Ранние страницы дают контроль с тем же способом извлечения текста.
    # Хосты контроля не участвуют в оценке доли.
    import hashlib
    def plain(s):
        return (s.str.strip().str.replace(r'(?m)^#{1,6}\s*','',regex=True)
                .str.replace('**','',regex=False).str.replace(r'\s+',' ',regex=True).str[:1100])
    a = d[(d.length>=500)&d.lang.isin(['en','ru'])].copy()
    a.text = plain(a.text)
    cc = cc.reset_index(drop=True).copy()
    cc.text = plain(cc.text)
    cc['bucket'] = cc.domain.map(lambda t:int(hashlib.sha256(t.encode()).hexdigest()[:8],16)%10)
    first = cc.year==cc.groupby('lang').year.transform('min')
    control = cc[first & (cc.bucket<7)].copy()
    control['label'] = 0
    cc = cc[~cc.domain.isin(control.domain)].copy()
    tr = pd.concat([a[a.fold>=2],control[control.bucket<4]],ignore_index=True)
    va = a[a.fold==1].copy()
    cal = pd.concat([a[(a.fold==0)&(a.label==1)],control[control.bucket>=4]],ignore_index=True)
    m = {name:train_model(name,f(tr.text),tr.label) for name,f in
         [('style',features),('tfidf',char_counts)]}
    t = threshold(va.label,predict(m,va.text))
    print('CC threshold:',round(t,4))
    cal['pred'] = (predict(m,cal.text)>=t).astype(int)
    cc['pred'] = (np.concatenate([predict(m,cc.text.iloc[i:i+200]) for i in range(0,len(cc),200)])>=t).astype(int)
    cc[['id','lang','year','domain','pred']].to_parquet('data/predictions/cc_pred.parquet',index=False)
    cal[['id','label','lang','pred']].to_csv('data/predictions/cal_pred.csv',index=False)
    res = make_shares(cc,cal)
    res.to_csv('reports/prevalence/cc_share.csv',index=False)
    by_topic = cc.assign(domain=cc.text.map(topic))
    make_shares(by_topic,cal).to_csv('reports/prevalence/cc_topics.csv',index=False)
    print(res[res.domain=='ALL'].round(3).to_string(index=False))
    return res

if __name__=='__main__':
    with threadpool_limits(2):
        cc = pd.concat([pd.read_parquet('data/cache/'+l+'.parquet') for l in ['en','ru']])
        initial(public(),cc)
        study_cc(public(),cc)
