from Armijo import Armijo
from Dataset import Dataset
from HeavyBall import HeavyBall
from LogisticRegression import LogisticRegression
from Nesterov import Nesterov

from os import listdir
from utils import conjgrad, lbfgsb
import numpy as np
from starting_points import default_method, even_method, odd_method, random_method
from config import mydtype
from plots import runtime_vs_error, inverse_error_vs_iterations

datasets = listdir('datasets')
optimizers = [Armijo(init_step=1e-2, shrink_factor=1e-1, slope=1e-1), HeavyBall(alpha=1e-3, beta=.99), Nesterov()]

load_run = False
save_run = True
do_plots = True

for dataset in datasets:
    lr = LogisticRegression(Dataset.load_from_file(f'datasets/{dataset}').min_max_scaling())
    p = lr.feature_size()
    x0 = np.ones(p, dtype=mydtype)
    xstar, ds_fstar = conjgrad(regression=lr, x0=x0, gtol=1e-10)
    print(f'DATASET: {dataset}')
    for optimizer in optimizers:
        prefix = f'logs/{optimizer.simple_name()}.{dataset}'
        mit = 1e3
        print(optimizer.simple_name())
        run_path = f'runs/{optimizer.simple_name()}.{dataset}'
        if load_run:
            optimizer.load_run(run_path)
        else:
            optimizer.descent(x0=default_method(xstar, distance=10), f=lr.loss, g=lr.gradient, gtol=1e-16, max_it=mit, pbar=False)
            if save_run:
                optimizer.save_run(run_path)
        
        min_opt = min(optimizer.f_values)
        if min_opt < ds_fstar:
            print(f'{optimizer.simple_name()} => {min_opt}')
            ds_fstar = min_opt
        
        continue
        optimizer.descent(x0=np.ones_like(x0, dtype=mydtype), f=lr.loss, g=lr.gradient, gtol=1e-10, max_it=mit)
        print(f'ones it: {len(optimizer.runtimes)}')
        optimizer.save_run(f'{prefix}.1s.log')
        optimizer.reset()

        dist = 10_000

        optimizer.descent(x0=default_method(x0, distance=dist), f=lr.loss, g=lr.gradient, gtol=1e-10, max_it=mit)
        print(f'default d={dist} it: {len(optimizer.runtimes)}')
        optimizer.save_run(f'{prefix}.d.log')
        optimizer.reset()

        optimizer.descent(x0=even_method(x0, distance=dist), f=lr.loss, g=lr.gradient, gtol=1e-10, max_it=mit)
        print(f'even d={dist} it: {len(optimizer.runtimes)}')
        optimizer.save_run(f'{prefix}.e.log')
        optimizer.reset()

        optimizer.descent(x0=odd_method(x0, distance=dist), f=lr.loss, g=lr.gradient, gtol=1e-10, max_it=mit)
        print(f'odd d={dist} it: {len(optimizer.runtimes)}')
        optimizer.save_run(f'{prefix}.o.log')
        optimizer.reset()
    if do_plots:
        for logtype in ['x', 'y', 'xy', '']:
            runtime_vs_error(optimizers, fstar=ds_fstar, logscale=logtype, path=f'plots/rve.{dataset}.{logtype}.svg')
            inverse_error_vs_iterations(optimizers, fstar=ds_fstar, logscale=logtype, path=f'plots/inv.{dataset}.{logtype}.svg')
    for o in optimizers:
        o.reset()