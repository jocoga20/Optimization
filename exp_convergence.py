from Armijo import Armijo
from HeavyBall import HeavyBall
from LogisticRegression import LogisticRegression
from Nesterov import Nesterov

from os import listdir
from utils import lbfgsb
import numpy as np
from starting_points import default_method, even_method, odd_method, random_method
from config import mydtype

datasets = listdir('datasets')
optimizers = [Armijo(init_step=1e-2, shrink_factor=1e-1, slope=1e-1), HeavyBall(alpha=1e-3, beta=.99), Nesterov()]

for dataset in datasets:
    print(f'{dataset}:')
    lr = LogisticRegression.load_from_file(f'datasets/{dataset}')
    p = lr.feature_size()
    x0 = np.ones(p, dtype=mydtype)
    xstar, fstar = lbfgsb(regression=lr, x0=x0, tol=1e-10)

    for optimizer in optimizers:
        print(f'{optimizer}:')
        optimizer.descent(x0=np.zeros_like(x0, dtype=mydtype), f=lr.loss, g=lr.gradient, eps=1e-10, max_it=1e4)
        print(f'zeros it: {len(optimizer.runtimes)}')
        optimizer.reset()

        optimizer.descent(x0=np.ones_like(x0, dtype=mydtype), f=lr.loss, g=lr.gradient, eps=1e-10, max_it=1e4)
        print(f'ones it: {len(optimizer.runtimes)}')
        optimizer.reset()

        dist = 10_000

        optimizer.descent(x0=default_method(x0, distance=dist), f=lr.loss, g=lr.gradient, eps=1e-10, max_it=1e4)
        print(f'default d={dist} it: {len(optimizer.runtimes)}')
        optimizer.reset()

        optimizer.descent(x0=even_method(x0, distance=dist), f=lr.loss, g=lr.gradient, eps=1e-10, max_it=1e4)
        print(f'even d={dist} it: {len(optimizer.runtimes)}')
        optimizer.reset()

        optimizer.descent(x0=odd_method(x0, distance=dist), f=lr.loss, g=lr.gradient, eps=1e-10, max_it=1e4)
        print(f'odd d={dist} it: {len(optimizer.runtimes)}')
        optimizer.reset()

        