import re
from urllib.parse import urlsplit
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse.csgraph import connected_components
from scipy.sparse import coo_matrix

def split(d):
    domain = d.url.map(lambda u: (urlsplit(u).hostname or '').removeprefix('www.'))
    norm = d.text.str.lower().str.replace(r'\s+',' ',regex=True).str.strip()
    assert d.id.is_unique and norm.is_unique
    x = TfidfVectorizer(ngram_range=(1,2),dtype=np.float32).fit_transform(norm.str[:5000])
    graph = (x @ x.T).tocoo()
    mask = (graph.data>=.87) & (graph.row<graph.col)
    i,j = list(graph.row[mask]),list(graph.col[mask])
    for ids in d.groupby(domain).indices.values():
        for k in ids[1:]:
            i.append(ids[0])
            j.append(k)
    a = coo_matrix((np.ones(len(i)),(i,j)),shape=(len(d),len(d)))
    d['group_id'] = connected_components(a,directed=False)[1]
    d['fold'] = -1
    cv = StratifiedGroupKFold(5,shuffle=True,random_state=42)
    for k,(_,test) in enumerate(cv.split(d,d.generator,d.group_id)):
        d.loc[test,'fold'] = k
    assert d.groupby('group_id').fold.nunique().max()==1
    return d
