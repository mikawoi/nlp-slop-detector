import argparse
import csv
import json
from pathlib import Path
import joblib
import numpy as np
from threadpoolctl import threadpool_limits
from model import features,char_counts

def predict(m,texts):
    a = m['style'].predict_proba(features(texts))[:,1]
    b = m['tfidf'].predict_proba(char_counts(texts))[:,1]
    return .6*a+.4*b

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--model',default=Path(__file__).parent/'weights/detector.joblib')
    args = parser.parse_args()
    m = joblib.load(args.model)
    with open(args.input,encoding='utf8') as src, open(args.output,'w',encoding='utf8',newline='') as dst:
        writer = csv.writer(dst)
        writer.writerow(['id','score','pred'])
        def flush(batch):
            scores = predict(m,[r['text'] for r in batch])
            assert np.isfinite(scores).all()
            for row,score in zip(batch,scores):
                writer.writerow([row['id'],float(score),int(score>=m['threshold'])])
        batch = []
        for line in src:
            if line.strip():
                batch.append(json.loads(line))
            if len(batch)==64:
                flush(batch)
                batch = []
        if batch: flush(batch)

if __name__=='__main__':
    with threadpool_limits(2): main()
