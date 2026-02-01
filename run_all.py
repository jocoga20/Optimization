import numpy as np
from Armijo import Armijo
from HeavyBall import HeavyBall
from Nesterov import Nesterov
import os
from LogisticRegression import LogisticRegression
from starting_points import even_method
from utils import conjgrad, lbfgsb

opts = [Armijo(.1, .5, .1), HeavyBall(5e-4, .9), Nesterov()]
datasets = ['a3a', 'colon-cancer', 'ionosphere', 'phishing']
for ds in datasets:
    ds = datasets[0]
    lr = LogisticRegression.load_from_file('datasets/' + ds).rescale()
    p = lr.feature_size()
    r = conjgrad(lr, np.zeros(p), 1e-10)
    print(r)
    print(np.dot(r.jac.T, r.jac))
    break