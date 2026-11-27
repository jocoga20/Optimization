import numpy as np
from optimizers import Armijo, HeavyBall, Nesterov
from LogisticRegression import LogisticRegression
from config import MY_GTOL, MY_LAMBDA
from utils import conjgrad

def join_floats(separator, values):
    return separator.join([str(v) for v in values])

opts = [Armijo(1, .1, 1e-4), HeavyBall(1, .99), Nesterov()]

for path in ['datasets/a3a', 'datasets/colon-cancer', 'datasets/ionosphere', 'datasets/phishing']:
    ds_sn = path.split('/')[1]
    lr = LogisticRegression.load_from_file(path, regularizer_constat=MY_LAMBDA).remove_constant_columns().standard_scaling()
    my_metric= lambda x: lr.loss(x)
    p = lr.feature_size()
    r = conjgrad(lr, x0=np.zeros(p), gtol=MY_GTOL)
    accuracies = [ds_sn, my_metric(r.x)]

    for opt in opts:
        x_best = opt.descent(x0=np.zeros(p), f=lr.loss, g=lr.gradient, gtol=MY_GTOL, max_it=10_000, pbar=True)
        accuracies.append(my_metric(x_best))
        opt.reset()
    print(join_floats(' & ', accuracies), end='\\\\\n')