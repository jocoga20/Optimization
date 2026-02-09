import os

from Armijo import Armijo
from HeavyBall import HeavyBall
from LogisticRegression import LogisticRegression
from Nesterov import Nesterov
from plots import inverse_error_vs_iterations, runtime_vs_error
from utils import conjgrad, lbfgsb
import numpy as np
from config import mydtype

opts = [Armijo(.1, .5, .1), HeavyBall(5e-4, .9), Nesterov()]

for ds in os.listdir('datasets'):
    lr = LogisticRegression.load_from_file(f'datasets/{ds}')
    p = lr.feature_size()
    _, fs = conjgrad(lr, np.zeros(p), 1e-20)

    for opt in opts:
        opt.descent(x0=np.zeros(p, dtype=mydtype), f=lr.loss, g=lr.gradient, eps=1e-10, max_it=10_000)
        opt.save_run(f'runs/{ds}.{opt}')
        fs = min(opt.f_values.min(), fs)
    
    runtime_vs_error(opts, fs, 'xy', ds, f'plots/{ds}.rve.png')
    inverse_error_vs_iterations(opts, fs, 'xy', ds, f'plots/{ds}.ivi.png')
    
    for opt in opts:
        opt.reset()