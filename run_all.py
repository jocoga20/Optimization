import numpy as np
from Armijo import Armijo
from HeavyBall import HeavyBall
from Nesterov import Nesterov
import os
from LogisticRegression import LogisticRegression
from starting_points import even_method
from utils import lbfgsb

opts = [Armijo(.1, .5, .1), HeavyBall(5e-4, .9), Nesterov()]

for ds in os.listdir('datasets'):
    lr = LogisticRegression.load_from_file('datasets/' + ds)
    p = lr.feature_size()
    xs, fs = lbfgsb(lr, np.zeros(p), 1e-10)
    
    x0 = even_method(xs, 1e4)

    for opt in opts:
        opt.descent(x0.copy(), f=lr.loss, g=lr.gradient, eps=1e-10, max_it = 10_000)
        opt.save_run(f'runs/{ds}.{opt}')
        opt.reset()