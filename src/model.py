import re
from collections import Counter
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

def clean(text):
    return text.strip()[:10000]

def style(text):
    s = clean(text)
    n = max(1,len(s))
    words = re.findall(r'[^\W\d_]+',s.lower())
    lines = [t.strip() for t in s.splitlines() if t.strip()]
    sent = re.split(r'(?<=[.!?])\s+|\n+',s)
    f = [np.log1p(n),len(words)/n,len(lines)/n]
    for seq in [words,lines,sent,s.split('\n\n')]:
        lens = np.array(list(map(len,seq)) or [0])
        f.extend([lens.mean(),lens.std(),lens.max(),len(set(seq))/max(1,len(seq))])
    for pattern in [r'\d',r'[A-ZА-ЯЁ]',r'[а-яёА-ЯЁ]',r'[a-zA-Z]',r'[^\w\s]',
                    r'  +',r' \n',r'\n\n',r'\n{3,}',r'\n ',r'(?m)^#{1,6} ',
                    r'(?m)^\s*[-*•]\s',r'(?m)^\s*\d+[.)] ',r'\*\*',r'http|www\.',
                    r'[.,:;!?]\w',r'[.!?] +[a-zа-я]',r'\b\w{10,}\b',r'\b\d{4}\b',
                    r'\b[A-ZА-Я]{2,}\b',r'\b\w+[-–]\w+\b',r'\d+:\d+',r'&\w+;']:
        f.append(len(re.findall(pattern,s))/n)
    for c in '\n\t #*-–—:;,.!?|/«»“”"’\'()[]_…\xa0@%':
        f.append(s.count(c)/n)
    for k in (1,2,3):
        grams = Counter(zip(*(words[i:] for i in range(k))))
        f.extend([len(grams)/max(1,len(words)),max(grams.values(),default=0)/max(1,len(words))])
    f += [int(s.endswith(('.', '!', '?'))),int(s.startswith('#')),
          int(bool(re.search(r'rephras|rewrit|перефраз|качество текст|quality of (the )?text|^sure[!,]',s[:350].lower())))]
    return f

def features(texts):
    return np.array([style(s) for s in texts],dtype=np.float32)

def char_counts(texts):
    v = HashingVectorizer(analyzer='char_wb',ngram_range=(2,4),n_features=2**18,
                          norm=None,alternate_sign=False,dtype=np.float32)
    return v.transform(map(clean,texts))

def train_model(name,x,y):
    if name=='style':
        m = HistGradientBoostingClassifier(max_iter=145,learning_rate=.075,max_leaf_nodes=15,
            l2_regularization=2,early_stopping=False,random_state=42)
    if name=='tfidf':
        m = make_pipeline(TfidfTransformer(sublinear_tf=True),
              LogisticRegression(C=4,class_weight='balanced',solver='liblinear',random_state=42,max_iter=500))
    if name=='e5':
        m = make_pipeline(StandardScaler(),LogisticRegression(C=.035,class_weight='balanced',max_iter=1000))
    return m.fit(x,y)

def threshold(y,s):
    p,r,t = precision_recall_curve(y,s)
    f = 2*p*r/(p+r+1e-12)
    return float(t[f[:-1].argmax()])


def predict(m,texts):
    a = m['style'].predict_proba(features(texts))[:,1]
    b = m['tfidf'].predict_proba(char_counts(texts))[:,1]
    return .6*a+.4*b
