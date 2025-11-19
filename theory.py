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
    calc_mode = True
    do_plot = True
    fs = r.loss(xs)

    max_runtime = -1
    min_runtime = 1

    # first plot
    for opt in optimizers:
        if calc_mode:
            opt.descent(x0=x0.copy(), f=r.loss, g=r.loss_gradient, eps=1e-10, max_it=50_000)
        
        f_values_path = f'theory/{name}-{method}-{opt}-f_values.npy'
        runtimes_path = f'theory/{name}-{method}-{opt}-runtimes.npy'

        if calc_mode:
            np.save(f_values_path, opt.f_values)
            np.save(runtimes_path, opt.runtimes)
        else:
            opt.f_values = np.load(f_values_path)
            opt.runtimes = np.load(runtimes_path)
    
        opt.f_values = opt.f_values - fs
        max_runtime = max(max_runtime, max(opt.runtimes))
        min_runtime = min(min_runtime, min(opt.runtimes))

        plt.scatter(opt.runtimes, opt.f_values, label=str(opt), marker='.')

    runtime_x = np.linspace(min_runtime, max_runtime, 10**5)

    plt.plot(runtime_x, 1/runtime_x, label='1/k')
    plt.plot(runtime_x, 1/(runtime_x**2), label='1/(k^2)')

    plt.xlabel('Runtime (ns)', fontsize=14)
    plt.ylabel('f_k - f*', fontsize=14)
    plt.title(name)
    plt.yscale('log')
    plt.legend(fontsize=12)
    if do_plot:
        plt.show()
    plt.clf()
    
    max_precision = -1
    min_precision = 1
    # second plot
    for opt in optimizers:
        plt.scatter(1/opt.f_values, list(range(len(opt.f_values))), label=str(opt), marker='.')
        max_precision = max(max_precision, max(1/opt.f_values))
        min_precision = min(min_precision, min(1/opt.f_values))
        opt.reset()
    
    precision_x = np.linspace(-10**10, 10**10, 10**5)
    plt.plot(1/precision_x, precision_x, label='1/err')
    plt.plot(precision_x, precision_x**0.5, label='1/sqrt(err)')
    plt.xlabel('1 / (f_k - f*)', fontsize=14)
    plt.ylabel('Iterations', fontsize=14)
    plt.title(name)
    plt.yscale('log')
    plt.legend(fontsize=12)
    if do_plot:
        plt.show()
    plt.clf()
    


optimizers = [Armijo(1e-1, .5, .1), HeavyBall(5e-4, .9), Nesterov()]
#optimizers = HeavyBall(1e-3, .99), HeavyBall(1e-3, .999)

def my_method(method_name, x0, optimizers):
    global method
    method = method_name
    return for_all(x0=x0, optimizers=optimizers)

dist = 10000
dataset_names = ['a3a', 'colon-cancer', 'ionosphere', 'phishing']

for name in dataset_names:
    method = ''
    r = LogisticRegression.load_from_file(f'datasets/{name}')
    xs = load_x_star(name)
    p = len(xs)

    const = dist / p ** 0.5

    #my_method(method_name='zero', x0=np.zeros(p), optimizers=optimizers)

    #my_method(method_name='one', x0=np.ones(p), optimizers=optimizers)

    #my_method(method_name='default', x0=xs + const, optimizers=optimizers)

    my_method(method_name='even', x0=xs + even(p) * const, optimizers=optimizers)

    #my_method(method_name='odd', x0=xs + odd(p) * const, optimizers=optimizers)
