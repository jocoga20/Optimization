from Armijo import Armijo
from HeavyBall import HeavyBall
from LogisticRegression import LogisticRegression
from Nesterov import Nesterov
import numpy as np

from plots import reverse_error_vs_iterations, runtime_vs_error
from utils import lbfgsb
from starting_points import random_method

optims = [Armijo(.1, .5, .1), HeavyBall(5e-4, .9), Nesterov()]
lr = LogisticRegression.load_from_file('datasets/a3a')
p = lr.feature_size()
x0 = random_method(np.zeros(p), 1)
_, fs = lbfgsb(lr, x0, 1e-10)

for optim in optims:
    xk = optim.descent(x0.copy(), lr.loss, lr.loss_gradient, 1e-10, 2_000, 1_000)

#reverse_error_vs_iterations(optims, fs, '')
reverse_error_vs_iterations(optims, fs, 'x')
reverse_error_vs_iterations(optims, fs, 'xy')


