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

def for_all(x0, optimizers, before_name, after_name):
    calc_mode = True
    plot_mode = True
    lens = []
    for opt in optimizers:
        if calc_mode:
            opt.descent(x0=x0.copy(), f=r.loss, g=r.loss_gradient, eps=1e-10, max_it=10_000)
        
        filename = f'{before_name}{opt}{after_name}.npy'

        if not calc_mode:
            opt.f_values = np.load(filename)
        else:
            np.save(filename, opt.f_values)
        
        f_values = opt.f_values

        if plot_mode:
            plt.title(f'{name} {method} ' + (f'd={dist}' if method != 'zero' and method != 'one' else ''))
            plt.plot(f_values, label=str(opt))
        lens.append(len(f_values))
        opt.reset()
    plt.xlabel('Iterations', fontsize=14)
    plt.ylabel('Loss', fontsize=14)
    plt.yscale('log')
    plt.legend(fontsize=12)
    plt.show()
    plt.clf()
    return lens



dataset_names = ['a3a', 'colon-cancer', 'ionosphere', 'phishing']
[Armijo(.1, .5, .1), Armijo(1, .5, .1), Armijo(10, .5, .1),
              HeavyBall(5e-4, .1), HeavyBall(5e-4, .99), HeavyBall(5e-4, .5), HeavyBall(1, .1), HeavyBall(1, .5), HeavyBall(1, .9),
              Nesterov()]

optimizers = [Armijo(1e-1, .5, .1), HeavyBall(5e-4, .9), Nesterov()]
#optimizers = HeavyBall(1e-3, .99), HeavyBall(1e-3, .999)



def my_method(method_name, x0, before, after, optimizers):
    global method
    method = method_name
    return for_all(x0=x0, optimizers=optimizers, before_name=before, after_name=after)

dist = 10000

for name in ['colon-cancer']:
    method = ''
    r = LogisticRegression.load_from_file(f'datasets/{name}')
    xs = load_x_star(name)
    p = len(xs)

    const = dist / p ** 0.5

    #lens = my_method(method_name='zero', x0=np.zeros(p), optimizers=optimizers, before=f'results/{name}-', after=f'-{0}')

    lens = my_method(method_name='one', x0=np.ones(p), optimizers=optimizers, before=f'results/{name}-', after=f'-{1}')

    #lens = my_method(method_name='default', x0=xs + const, optimizers=optimizers, before=f'results/{name}-{method}-', after=f'-d={dist}')

    #lens = my_method(method_name='even', x0=xs + even(p) * const, optimizers=optimizers, before=f'results/{name}-{method}-', after=f'-d={dist}')

    #lens = my_method(method_name='odd', x0=xs + odd(p) * const, optimizers=optimizers, before=f'results/{name}-{method}-', after=f'-d={dist}')
