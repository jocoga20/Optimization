import numpy as np
import pandas as pd
from tqdm import tqdm

from LogisticRegression import LogisticRegression
from utils import conjgrad, lbfgsb, find_constant_columns
from config import mydtype

rows = []

for path in ['datasets/a3a', 'datasets/colon-cancer', 'datasets/ionosphere', 'datasets/phishing']:
    lr = LogisticRegression.load_from_file(path).remove_constant_columns().standard_scaling()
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
            "success": r.success,
            "msg": r.message,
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
            "it": r.nit,
            "success": r.success,
            "msg": r.message,
            "g2": np.linalg.norm(r.jac, ord=2)
        }

        rows.append(row)

    pd.DataFrame(rows).to_csv('results.csv', index=False)