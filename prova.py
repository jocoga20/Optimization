import numpy as np

from LogisticRegression import LogisticRegression
from config import MY_GTOL
from optimizers import Armijo, HeavyBall, Nesterov
from plots import runtime_vs_error, inverse_error_vs_iterations
from utils import conjgrad

opts = [Armijo(1, .1, 1e-4), HeavyBall(1, 0.99), Nesterov()]

for ds in ['datasets/a3a', 'datasets/colon-cancer', 'datasets/ionosphere', 'datasets/phishing']:
    lr = LogisticRegression.load_from_file(ds, lambda_=5e-7).remove_constant_columns().standard_scaling()
    p = lr.feature_size()

    fstar = conjgrad(lr, np.zeros(p), MY_GTOL, show_actual_gtol=True).fun

    for o in opts:
        o.descent(x0=np.zeros(p), f=lr.loss, g=lr.gradient, gtol=MY_GTOL, max_it=5e3, pbar=True)
        fstar = min(o.best_fk, fstar)

    sn = ds.split('/')[1]
    runtime_vs_error(opts, fstar, 'xy', path=f'plots/rve.{sn}.png', title=sn)
    inverse_error_vs_iterations(opts, fstar, 'xy', path=f'plots/iei.{sn}.png', title=sn)

    for o in opts:
        o.reset()