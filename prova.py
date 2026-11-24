import numpy as np
from tqdm import tqdm

from LogisticRegression import LogisticRegression
from utils import conjgrad
from config import mydtype
import pandas as pd

reg_consts = [10**i for i in range(0, -7, -1)] + [0]
data = []
for ds in tqdm(['datasets/a3a', 'datasets/ionosphere', 'datasets/colon-cancer', 'datasets/phishing']):
    lr = LogisticRegression.load_from_file(ds).standard_scaling()
    p = lr.feature_size()
    for rc in reg_consts:
        lr.regularizer_constant = rc
        xs, fs = conjgrad(regression=lr, x0=np.zeros(p, dtype=mydtype), gtol=1e-10)
        data.append({'dataset': ds, 'loss': lr.loss_separated(xs)[0], 'accuracy': lr.accuracy(xs), 'lambda': rc})

pd.DataFrame(data).to_csv('result_rc.csv', index=False)