from Armijo import Armijo
from HeavyBall import HeavyBall
from LogisticRegression import LogisticRegression
from Nesterov import Nesterov
import numpy as np

from plots import inverse_error_vs_iterations, runtime_vs_error
from utils import lbfgsb
from starting_points import random_method

optims = [Armijo(.1, .5, .1), HeavyBall(5e-4, .9), Nesterov()]
lr = LogisticRegression.load_from_file('datasets/colon-cancer')
p = lr.feature_size()
x0 = random_method(np.zeros(p), 1)
_, fs = lbfgsb(lr, x0, 1e-10)
from sys import argv
save_mode = int(argv[1])

for optim in optims:
    xk = optim.descent(x0.copy(), lr.loss, lr.loss_gradient, 1e-10, 10_000)
    path = f'runs/{optim}'
    if save_mode:
        optim.save_run(path)
    else:
        optim.load_run(path)

if not save_mode:
    for k in range(3):
        inverse_error_vs_iterations([optims[k]], fs, title='colon-cancer', logscale='')

