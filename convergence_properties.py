import numpy as np

from LogisticRegression import LogisticRegression
from config import MY_GTOL
from optimizers import DescentMethod
from utils import conjgrad
from starting_points import random_method

seeds = list(range(3))
distances = [10, 100, 1000]

def experiments(seeds, distances, optimizers: list[DescentMethod], result_file: str):
    with open(result_file, 'w') as file:
        for ds in ['datasets/a3a', 'datasets/colon-cancer', 'datasets/ionosphere', 'datasets/phishing']:
            lr = LogisticRegression.load_from_file(ds, lambda_=5e-7).remove_constant_columns().standard_scaling()
            p = lr.feature_size()
            xs = conjgrad(lr, np.zeros(p), 1e-6, True).x
            for s in seeds:
                for d in distances:
                    x0 = random_method(xs, d, s)
                    for opt in optimizers:
                        opt.descent(x0, lr.loss, lr.gradient, MY_GTOL, 1e4, pbar=True)
                        gn = np.linalg.norm(lr.gradient(opt.best_xk))