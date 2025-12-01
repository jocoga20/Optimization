from Armijo import Armijo
from HeavyBall import HeavyBall
from LogisticRegression import LogisticRegression
from utils import lbfgsb
from starting_points import even_method, odd_method
import numpy as np
from plots import runtime_vs_error

r = LogisticRegression.load_from_file('datasets/colon-cancer')
p = r.feature_size()

opt = HeavyBall(alpha=0.001, beta=.999)

xs, fs = lbfgsb(r, np.random.random(size=p), 1e-10)

x0 = odd_method(xs, 1)

print(np.linalg.norm(x0 - xs))

xk = opt.descent(x0, r.loss, r.loss_gradient, eps=1e-9, max_it=1e5, print_every=1000)

its = list(range(len(opt.f_values)))
runtime_vs_error(fk=opt.f_values, fstar=np.array(0), runtime=its)