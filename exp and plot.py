from matplotlib import pyplot as plt
import numpy as np

from Armijo import Armijo
from HeavyBall import HeavyBall
from LogisticRegression import LogisticRegression
from Nesterov import Nesterov

def load_x_star(dataset_name):
    return np.load(f'utils/{dataset_name}-x_star.npy')

def even(p):
    x = np.ones(p)
    for i in range(1, p, 2):
        x[i] = -x[i]
    return x

def odd(p):
    return even(p) * -1

def for_all(x0, optimizers):
    for opt in optimizers:
        plt.plot(opt.f_values, label=str(opt))
        
        opt.descent(x0=x0.copy(), f=r.loss, g=r.loss_gradient, eps=1e-10, max_it=10_000)
        """path = f'{before_opt_name}{opt}{after_opt_name}'
        
        filename = path + '-f_values.npy'
        print(f'Saving "{filename}"')
        np.save(filename, opt.f_values)

        filename = path + '-runtimes.npy'
        print(f'Saving "{filename}"')
        np.save(filename, opt.runtimes)"""
        
        opt.reset()

    plt.title(name)
    plt.legend()
    plt.show()
    plt.clf()

dataset_names = ['a3a', 'colon-cancer', 'ionosphere', 'phishing']
[Armijo(.1, .5, .1), Armijo(1, .5, .1), Armijo(10, .5, .1),
              HeavyBall(5e-4, .1), HeavyBall(5e-4, .99), HeavyBall(5e-4, .5), HeavyBall(1, .1), HeavyBall(1, .5), HeavyBall(1, .9),
              Nesterov()]

optimizers = HeavyBall(5e-4, .99), HeavyBall(5e-4, .1), HeavyBall(5e-4, .5)

distances = [1e-4, 1, 1e4]

for name in dataset_names:
    r = LogisticRegression.load_from_file(f'datasets/{name}')
    xs = load_x_star(name)
    print(name)
    p = len(xs)
    # zero
    print('zero')
    for_all(x0=np.zeros(p), optimizers=optimizers)