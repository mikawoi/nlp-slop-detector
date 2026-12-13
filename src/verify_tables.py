"""Сверка отчётных метрик на отложенных прогнозах."""
import numpy as np
import pandas as pd
from src.official.evaluate import evaluate
from src.train import public

def verify():
    data = public()
    oof = pd.read_csv('data/predictions/oof.csv',dtype={'id':str})
    saved = pd.read_csv('reports/training/metrics.csv').set_index('method')
    assert set(oof.method)==set(saved.index)
    assert data.groupby('group_id').fold.nunique().max()==1
    for name,p in oof.groupby('method'):
        assert p.id.is_unique and set(p.id)==set(data.id)
        assert np.isfinite(p.score).all() and p.pred.isin([0,1]).all()
        scores = evaluate(data,p,n_boot=1000 if name=='blend' else 0,seed=42)
        for k,x in saved.loc[name].items():
            np.testing.assert_allclose(scores[k],x,atol=1e-8)
        print(name,round(scores['pr_auc'],4),round(scores['f1'],4))
        if name=='blend':
            print('PR-AUC, 95%',scores['pr_auc_ci95'])
            print('ROC-AUC, 95%',scores['roc_auc_ci95'])
            print(pd.crosstab(data.label,p.set_index('id').loc[data.id,'pred'].to_numpy()))
            p[['id','score','pred']].to_csv('data/predictions/oof_blend.csv',index=False)
    for path in ['reports/prevalence/cc_share.csv','reports/prevalence/cc_topics.csv']:
        a = pd.read_csv(path)
        assert list(a)=='year lang domain n_docs raw_share corrected_share ci_low ci_high'.split()
        assert a.notna().all().all() and not a.duplicated(['year','lang','domain']).any()
        assert (a.n_docs>0).all() and a.raw_share.between(0,1).all()
        assert (a.ci_low>=0).all() and (a.ci_high<=1).all()
        assert a.corrected_share.between(a.ci_low,a.ci_high).all()
        print(path, a[a.domain!='ALL'].groupby('lang').domain.nunique().to_dict())
    from src.controls import topics, edits
    from src.shares import make_shares
    for func, path in [(topics, 'reports/training/topic_control.csv'),
                       (edits, 'reports/robustness/edit_control.csv')]:
        saved = pd.read_csv(path)
        pd.testing.assert_frame_equal(saved, func(save=False), check_dtype=False, atol=1e-8)
    cc = pd.read_parquet('data/predictions/cc_pred.parquet')
    cal = pd.read_csv('data/predictions/cal_pred.csv', dtype={'id': str})
    expected = make_shares(cc, cal, save=False)
    pd.testing.assert_frame_equal(pd.read_csv('reports/prevalence/cc_share.csv'), expected,
                                  check_dtype=False, atol=1e-8)
    print('Проверил темы, перефразирование и все строки cc_share.csv')
    print('OK')

if __name__=='__main__':
    verify()
