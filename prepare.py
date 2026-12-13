import pandas as pd
import numpy as np
from scipy import sparse
from model import features,char_counts
from split import split

d = split(pd.read_parquet('data/public.parquet').reset_index(drop=True))
print(d.groupby('fold').label.agg(['size','sum']),d.group_id.nunique(),flush=True)
d[['id','group_id','fold']].to_csv('data/folds.csv',index=False)
np.save('cache/style.npy',features(d.text))
print('style ready',flush=True)
x = char_counts(d.text)
sparse.save_npz('cache/char.npz',x,compressed=False)
print(x.shape,x.nnz)
