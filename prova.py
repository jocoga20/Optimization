import numpy as np

from LogisticRegression import LogisticRegression
from config import MY_GTOL
from optimizers import Armijo, HeavyBall, Nesterov
from plots import runtime_vs_error

opts = [Armijo(1, .1, 1e-4), HeavyBall(1, 0.99), Nesterov()]

for ds in ['datasets/a3a', 'datasets/colon-cancer', 'datasets/ionosphere', 'datasets/phishing']:
    lr = LogisticRegression.load_from_file(ds, lambda_=5e-7).remove_constant_columns().standard_scaling()
    p = lr.feature_size()

    for o in opts:
        o = Nesterov()
        o.descent(x0=np.zeros(p), f=lr.loss, g=lr.gradient, gtol=MY_GTOL, max_it=1e4, pbar=True)

    runtime_vs_error

    for o in opts:
        o.reset()