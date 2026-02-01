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
        fs = float('inf')
        opt.load_run(f'runs/{ds}.{opt}')
        fs = min(opt.f_values.min(), fs)

    print(fs)
    for i in range(len(opts)):
        inverse_error_vs_iterations([opts[i]], fs, 'xy', ds)

    for opt in opts:
        opt.reset()

# runtime_vs_error([opts[i]], fs, 'xy', ds)