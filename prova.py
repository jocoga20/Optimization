from Armijo import Armijo
from LogisticRegression import LogisticRegression
import starting_points as sp
import numpy as np
import plots
from utils import lbfgsb

lr = LogisticRegression.load_from_file('datasets/a3a')
p = lr.feature_size()
opt = Armijo(init_step=.1, shrink_factor=.5, slope=.1)
x0 = sp.default_method(np.zeros(p), 10)
xs, fs = lbfgsb(lr, x0, 1e-10)
opt.descent(x0, lr.loss, lr.loss_gradient, 1e-10, 1e4, 1_000)
plots.reverse_error_vs_iterations(fk=opt.f_values, fstar=fs, xlogscale=False)