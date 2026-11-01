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

#optims = [Armijo(1e-2, .1, .1), Armijo(1e-3, .1, .1), Armijo(1e-4, .1, .1)]
optims = [Armijo(1e-3, .1, .1), HeavyBall(1e-3, .5), Nesterov()]
names = ['a3a', 'colon-cancer', 'ionosphere', 'phishing']
ext = 'jpg'
for dsname in names:
    for lam in [0, 10]:
        lr = LogisticRegression(Dataset.load_from_file(f'datasets/{dsname}'), lam)
        p = lr.feature_size()
        xs, fs = conjgrad(regression=lr, x0=np.ones(p, dtype=mydtype), gtol=1e-20)
        best_optim = 'CG'
        print(f'ACC: {lr.accuracy(xs)*100}')
        x0 = np.zeros(p)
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
            runtime_vs_error(optims, fs - 1e-12, logscale='xy', path=f'plots/rve.{dsname}.{lam}.xy.{ext}', title=(dsname + r' $\lambda$ = ' + str(lam)))
            inverse_error_vs_iterations(optims, fs - 1e-12, logscale='xy', path=f'plots/iei.{dsname}.{lam}.xy.{ext}')
            inverse_error_vs_iterations(optims, fs - 1e-12, logscale='x', path=f'plots/iei.{dsname}.{lam}.x.{ext}')
            inverse_error_vs_iterations(optims, fs - 1e-12, logscale='y', path=f'plots/iei.{dsname}.{lam}.y.{ext}')

        for opt in optims:
            opt.reset()