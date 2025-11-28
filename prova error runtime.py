from Armijo import Armijo
from LogisticRegression import LogisticRegression
from utils import lbfgsb
from starting_points import random_far_from
import numpy as np

r = LogisticRegression.load_from_file('datasets/a3a')
p = r.feature_size()

opt = Armijo(init_step=1e-2, shrink_factor=1e-1, slope=1e-1)

xs, fs = lbfgsb(r, np.random.random(size=p), 1e-10)

x0 = random_far_from(xs, 1)

print(np.linalg.norm(x0 - xs))

xk = opt.descent(x0, r.loss, r.loss_gradient, eps=1e-9, max_it=1e5, print_every=1000)

fk = r.loss(xk)

print(fk - fs)