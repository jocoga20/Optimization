from Armijo import Armijo
from HeavyBall import HeavyBall
from LogisticRegression import LogisticRegression
from Nesterov import Nesterov

from os import listdir
from utils import lbfgsb
import numpy as np
from config import mydtype

def show_results(xk, fk, lr):
    # lr.accuracy(xk) to see the percentage instead of fraction
    print(f'Accuracy: {lr.accuracy_fraction(xk)}, Loss: {fk}\n')

datasets = listdir('datasets')
optimizers = [Armijo(init_step=1e-2, shrink_factor=1e-1, slope=1e-1), HeavyBall(alpha=1e-3, beta=.99), Nesterov()]

for dataset in datasets:
    print(f'{dataset}:')
    lr = LogisticRegression.load_from_file(f'datasets/{dataset}')
    p = lr.feature_size()
    x0 = np.ones(p, dtype=mydtype)
    print(f'L-BFGS-B:')
    xstar, fstar = lbfgsb(regression=lr, x0=x0, tol=1e-10)
    show_results(xstar, fstar, lr)

    for optimizer in optimizers:
        print(f'{optimizer}:')
        xk = optimizer.descent(x0=x0.copy(), f=lr.loss, g=lr.gradient, gtol=1e-10, max_it=1e4)
        fk = optimizer.f_values[-1]
        show_results(xk, fk, lr)
