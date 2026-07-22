from collections import Counter

import numpy as np

from Armijo import Armijo
from Dataset import Dataset
from HeavyBall import HeavyBall
from LogisticRegression import LogisticRegression
from Nesterov import Nesterov
from plots import runtime_vs_error, inverse_error_vs_iterations
from starting_points import even_method, odd_method, random_method
from utils import conjgrad
from config import mydtype

def all_unique(values):
    return len(list(set(list(values)))) == len(list(values))

def load_run(filepath):
    return np.load(filepath, allow_pickle=False)

optims = [Nesterov()]
for dsname in ['a3a', 'colon-cancer', 'ionosphere', 'phishing']:
    lr = LogisticRegression(Dataset.load_from_file(f'datasets/{dsname}'))
    p = lr.feature_size()
    xs, fs = conjgrad(regression=lr, x0=np.ones(p, dtype=mydtype), gtol=1e-20)
    best_optim = 'CG'
    print(f'ACC: {lr.accuracy(xs)*100}')
    x0 = even_method(xs, 10)

    print(dsname)
    for opt in optims:
        print(opt.simple_name())
        if False:
            opt.load_run(f'runs/{dsname}.{opt.simple_name()}')
        else:
            xn = opt.descent(x0=x0, f=lr.loss, g=lr.gradient, gtol=1e-20, max_it=1e5, pbar=True)
            print(f'ACC: {lr.accuracy(xn)*100}')
            
        min_opt = min(opt.f_values)
        
        if min_opt < fs:
            fs = min_opt
            best_optim = opt.simple_name()

    if True:
        print(best_optim, fs)
        runtime_vs_error(optims, fs - 1e-12, logscale='xy', path=f'plots/rve.{dsname}.svg')
        inverse_error_vs_iterations(optims, fs - 1e-12, logscale='xy', path=f'plots/iei.{dsname}.svg')


    for opt in optims:
        opt.reset()