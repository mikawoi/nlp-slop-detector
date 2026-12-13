from pathlib import Path
import pandas as pd
import numpy as np
from scipy import sparse
from src.model import features,char_counts
from src.split import split

for folder in ['data/processed','data/cache','data/predictions','weights',
               'reports/training','reports/robustness','reports/prevalence']:
    Path(folder).mkdir(parents=True,exist_ok=True)

d = split(pd.read_parquet('data/official/public.parquet').reset_index(drop=True))
print(d.groupby('fold').label.agg(['size','sum']),d.group_id.nunique(),flush=True)
d[['id','group_id','fold']].to_csv('data/processed/folds.csv',index=False)
np.save('data/cache/style.npy',features(d.text))
print('style ready',flush=True)
x = char_counts(d.text)
sparse.save_npz('data/cache/char.npz',x,compressed=False)
print(x.shape,x.nnz)
