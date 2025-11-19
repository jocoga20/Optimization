import numpy as np
from Armijo import Armijo
from HeavyBall import HeavyBall
from LogisticRegression import LogisticRegression
from scipy.optimize import minimize
from Nesterov import Nesterov

dataset_names = ['a3a', 'colon-cancer', 'ionosphere', 'phishing']

optimizers = [Armijo(init_step=0.1, shrink_factor=0.5, slope=0.1),
              HeavyBall(alpha=5e-4, beta=0.99),
              Nesterov()]

with open('results/accuracy.txt', 'w') as acc_file, open('results/loss.txt', 'w') as loss_file:
    for name in dataset_names:
        r = LogisticRegression.load_from_file(f'datasets/{name}')
        p = r.get_feature_dimension()
        x0 = np.ones(p)
        xs = minimize(x0=x0, fun=r.loss, jac=r.loss_gradient, tol=1e-10).x

        lbfgs_acc = r.accuracy(xs)
        lbfgs_loss = r.loss(xs)

        acc_file.write(f'{name} & {lbfgs_acc}')
        loss_file.write(f'{name} & {lbfgs_loss}')

        for opt in optimizers:
            xf = opt.descent(x0=x0.copy(), f=r.loss, g=r.loss_gradient, eps=1e-10, max_it=10_000)
            opt_acc = r.accuracy(xf)
            opt_loss = r.loss(xf)
            acc_file.write(f' & {opt_acc}')
            loss_file.write(f' & {opt_loss}')
        
        acc_file.write('\\\\\n')
        loss_file.write('\\\\\n')