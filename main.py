from matplotlib import pyplot as plt
import numpy as np

from Armijo import Armijo
from HeavyBall import HeavyBall
from LogisticRegression import LogisticRegression
from scipy.optimize import minimize

from Nesterov import Nesterov

def even(p):
    x = np.ones(p)
    for i in range(1, p, 2):
        x[i] *= -1
    return x

def odd(p):
    return even(p) * -1

def x0_from_method_name(method, p, dist, r):
    xs = minimize(x0=np.zeros(p), fun=r.loss, jac=r.loss_gradient, tol=1e-10).x
    if method == 'zero':
        x0 = np.zeros(p)
    elif method == 'one':
        x0 = np.ones(p)
    elif method == 'default':
        x0 = xs + np.ones(p) * dist / p ** 0.5
    elif method == 'even':
        x0 = xs + even(p) * dist / p ** 0.5
    elif method == 'odd':
        x0 = xs + odd(p) * dist / p ** 0.5
    else:
        print('Metodo sconosciuto')
        return None
    return x0, xs

bot = 1
sx = 1e-10

def error_runtime(fs, optimizers, log_level):
    for opt in optimizers:
        its = list(range(len(opt.f_values)))
        plt.scatter(x=its, y=opt.f_values - fs, label=str(opt), marker='.', s=12)
    
    # plt.xlim(left=bot)
    # plt.ylim(bottom=bot)
    plt.xlabel('Runtime (ns)')
    #plt.xlabel('Its')
    plt.ylabel('f_k - f*')
    if log_level >= 1:
        plt.yscale('log')
        if log_level >= 2:
            plt.xscale('log')
    plt.legend(fontsize=14)
    plt.show()

def iteration_rev_error(fs, optimizers, log_level):
    for opt in optimizers:
        its = list(range(len(opt.f_values)))
        plt.scatter(x=abs(1/(opt.f_values - fs)), y=its, label=str(opt), marker='.', s=12)
    
    # plt.xlim(left=sx)
    # plt.ylim(bottom=bot)
    plt.ylabel('Iterations')
    plt.xlabel('1/(f_k - f*)')
    
    if log_level >= 1:
        plt.yscale('log')
        if log_level >= 2:
            plt.xscale('log')
    plt.legend(fontsize=14)
    plt.show()

def iteration_graph(optimizers, log_level):
    plt.xlabel('Iterations')
    plt.ylabel('Loss')
    plt.yscale('log')
    plt.xscale('log')

    for opt in optimizers:
        plt.plot(opt.f_values, label=str(opt))
    plt.show()
    plt.clf()

def calc_all(method, ds_name, optimizers, do_plots, calc_mode, dist=None, log_level=2):
    if method == 'one' or method == 'zero':
        dist = None
    r = LogisticRegression.load_from_file(f'datasets/{ds_name}')
    p = r.get_feature_dimension()
    x0, xs = x0_from_method_name(method, p, dist, r)
    fs = r.loss(xs)

    for opt in optimizers:
        f_values_path = f'results/{ds_name}-{opt}-{method}' + ('' if dist is None else f' -d={dist}') + '-f_values.npy'
        runtimes_path = f'results/{ds_name}-{opt}-{method}' + ('' if dist is None else f' -d={dist}') + '-runtimes.npy'

        if calc_mode:
            opt.descent(x0=x0.copy(), f=r.loss, g=r.loss_gradient, eps=1e-10, max_it=10_000)
            np.save(f_values_path, opt.f_values)
            np.save(runtimes_path, opt.runtimes)
        else:
            opt.f_values = np.load(f_values_path)
            opt.runtimes = np.load(runtimes_path)

    if do_plots:
        # plt.title(method)
        # iteration_graph(optimizers, log_level)
        error_runtime(fs, optimizers, log_level)
#        iteration_rev_error(fs, optimizers, log_level)

    for opt in optimizers:
        opt.reset()



# names = ['a3a', 'colon-cancer', 'ionosphere', 'phishing']
# methods = ['zero', 'one', 'default', 'even', 'odd']
# for name in names:
#     for method in methods:
#         calc_all(method=method, ds_name=name, optimizers=opts, dist=10**4, do_plots=True, calc_mode=True, log_level=2)

opts = [Armijo(.1,.5,.1), HeavyBall(5e-4, .9), Nesterov()]

cases = [('ionosphere', 'even')]

for name, method in cases:
    calc_all(method, name, opts, do_plots=True, calc_mode=True, dist=10**4, log_level=2)