import numpy as np
from Armijo import Armijo
from HeavyBall import HeavyBall
from Nesterov import Nesterov
import os
from LogisticRegression import LogisticRegression
from starting_points import even_method
from utils import conjgrad, lbfgsb
from numpy import float128 as mydtype

opts = [Armijo(.1, .5, .1), HeavyBall(5e-4, .9), Nesterov()]
datasets = ['a3a', 'colon-cancer', 'ionosphere', 'phishing']


for ds in datasets:
    lr = LogisticRegression.load_from_file(f'datasets/{ds}')
    p = lr.feature_size()
    fvals = []

    for opt in opts:
        print(opt)
        opt.descent(x0=np.zeros(p), f=lr.loss, g=lr.gradient, eps=1e-10, max_it=10_000, print_every=1000)
        fvals.append(min(opt.f_values))

    _, fs = conjgrad(lr, np.ones(p, dtype=mydtype), 1e-20)
    fvals.append(fs)
    print(np.array(fvals, dtype=mydtype).argmin())
    print(fvals)
    break