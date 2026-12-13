"""Две проверки по сохранённым парам и прогнозам, без переобучения детектора."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.feature_extraction.text import TfidfVectorizer

from src.shares import topic


def topics(save=True):
    d = pd.read_parquet('data/processed/controlled.parquet')
    assert d.groupby('group_id').size().eq(2).all()
    assert d.groupby('group_id').cv.nunique().eq(1).all()
    assert d.groupby('group_id').label.sum().eq(1).all()
    d['topic'] = d.text.map(topic)
    # Обеим версиям присваиваю тему независимо, по тем же словам, что и в FineWeb.
    x = pd.get_dummies(d.topic, dtype=float)
    out = np.zeros(len(d))
    for k in range(5):
        test = d.cv == k
        train = ~d.cv.isin([k, (k + 1) % 5])
        clf = LogisticRegression(max_iter=500).fit(x[train], d.label[train])
        out[test] = clf.predict_proba(x[test])[:, 1]
    d['score'] = out

    # Для каждой генерации сравниваю близость к исходнику и ко всем чужим
    # фрагментам на том же языке. Эти признаки в детектор не передаю.
    rows = []
    for lang, part in d.groupby('lang'):
        h = part[part.label == 0].set_index('group_id')
        g = part[part.label == 1].set_index('group_id').loc[h.index]
        v = TfidfVectorizer(token_pattern=r'(?u)\b\w{4,}\b')
        z = v.fit_transform(pd.concat([h.text, g.text]))
        n = len(h)
        sim = (z[:n] @ z[n:].T).toarray()
        rows.append(dict(lang=lang, pairs=n, same_topic=int((h.topic == g.topic).sum()),
                         both_other=int(((h.topic == 'other') & (g.topic == 'other')).sum()),
                         own_cos=sim.diagonal().mean(), other_cos=sim[~np.eye(n, dtype=bool)].mean(),
                         topic_auc=roc_auc_score(part.label, part.score)))
    table = pd.DataFrame(rows)
    table.loc[len(table)] = ['all', table.pairs.sum(), table.same_topic.sum(), table.both_other.sum(),
                             np.average(table.own_cos, weights=table.pairs),
                             np.average(table.other_cos, weights=table.pairs),
                             roc_auc_score(d.label, d.score)]
    if save:
        table.to_csv('reports/training/topic_control.csv', index=False)
    return table


def edits(save=True):
    a = pd.read_csv('data/predictions/attacks.csv', dtype={'source_id': str})
    a = a[a.kind.isin(['attack', 'edit']) & ~a['copy']].copy()
    folds = pd.read_csv('data/processed/folds.csv', dtype={'id': str}).set_index('id').fold
    limits = pd.read_csv('reports/training/thresholds.csv').query("method == 'blend'").set_index('fold').threshold
    a['threshold'] = a.source_id.map(folds).map(limits)
    assert a.threshold.notna().all()
    rows = []
    for kind, b in a.groupby('kind'):
        for suffix in ['', '_equal']:
            before = b['before' + suffix] >= b.threshold
            after = b['after' + suffix] >= b.threshold
            if not suffix:
                assert (before == b.before_pred).all() and (after == b.after_pred).all()
            rows.append(dict(kind=kind, length='equal' if suffix else 'original',
                             sources=b.source_id.nunique(), n=len(b),
                             before=before.sum(), after=after.sum(),
                             lost=(before & ~after).sum(), gained=(~before & after).sum(),
                             before_rate=before.mean(), after_rate=after.mean()))
    table = pd.DataFrame(rows)
    if save:
        table.to_csv('reports/robustness/edit_control.csv', index=False)
    return table


if __name__ == '__main__':
    print(topics().round(3).to_string(index=False))
    print(edits().round(3).to_string(index=False))
