import os

from Armijo import Armijo
from HeavyBall import HeavyBall
from LogisticRegression import LogisticRegression
from Nesterov import Nesterov
from plots import inverse_error_vs_iterations, runtime_vs_error
from utils import lbfgsb
import numpy as np

opts = [Armijo(.1, .5, .1), HeavyBall(5e-4, .9), Nesterov()]

for ds in os.listdir('datasets'):
    for opt in opts:
        opt.load_run(f'runs/{ds}.{opt}')
    lr = LogisticRegression.load_from_file(f'datasets/{ds}')
    p = lr.feature_size()
    xs, fs = lbfgsb(lr, np.zeros(p), 1e-10)
    print(fs)
    inverse_error_vs_iterations(opts, fs, ds, '')

    for opt in opts:
        opt.reset()