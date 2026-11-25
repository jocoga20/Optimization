import numpy as np
import optuna
import pandas as pd
from tqdm import tqdm

from LogisticRegression import LogisticRegression
from utils import conjgrad, lbfgsb
from config import mydtype
from sklearn.preprocessing import normalize

rows = []

for path in tqdm(['datasets/a3a', 'datasets/colon-cancer', 'datasets/ionosphere', 'datasets/phishing']):

    lr = LogisticRegression.load_from_file(path).standard_scaling()
    lr.X *= 1e2
    p = lr.feature_size()

    for rc in tqdm([10**i for i in range(-16, 1, 1)] + [0]):
        lr.regularizer_constant = rc
        r = conjgrad(lr, np.zeros(p, dtype=mydtype), gtol=1e-10)
        loss, reg = lr.loss_separated(r.x)
        row = {
            "dataset": path,
            "optimizer": 'conjgrad',
            "accuracy": lr.accuracy(r.x),
            "loss": loss,
            "reg": reg,
            "tot_loss": loss + reg,
            "lambda": rc,
            "it": r.nit,
            "g2": np.linalg.norm(r.jac, ord=2)
        }

        rows.append(row)

        r = lbfgsb(lr, np.zeros(p, dtype=mydtype), gtol=1e-10)
        loss, reg = lr.loss_separated(r.x)
        row = {
            "dataset": path,
            "optimizer": 'lbfgsb',
            "accuracy": lr.accuracy(r.x),
            "loss": loss,
            "reg": reg,
            "tot_loss": loss + reg,
            "lambda": rc,
        }

        rows.append(row)

    pd.DataFrame(rows).to_csv('results.csv', index=False)