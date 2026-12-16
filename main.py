from pathlib import Path

import numpy as np

from LogisticRegression import LogisticRegression
from optimizers import DescentMethod, Armijo, HeavyBall, Nesterov
from utils import conjgrad
from plot_utils import runtime_vs_error, inverse_error_vs_iterations


def experiments(datasets: list[str] | str, lambdas: list[float] | float, optimizers: list[DescentMethod] | DescentMethod):
    if isinstance(datasets, str):
        datasets = [datasets]

    if isinstance(lambdas, float):
        lambdas = [lambdas]

    if isinstance(optimizers, DescentMethod):
        optimizers = [optimizers]
    
    for ds in datasets:
        lr = LogisticRegression.load_from_file(ds, lambda_=0).remove_constant_columns().standard_scaling()
        p = lr.feature_size()

        for l in lambdas:
            lr.lambda_ = l
            fs = conjgrad(lr, x0=np.zeros(p), gtol=1e-20).fun

            for o in optimizers:
                o.reset()
                o.descent(x0=np.zeros(p), f=lr.loss, g=lr.gradient, gtol=1e-6, max_it=50, pbar=True)

            dir_path = f'plots/lam_{l}/{ds}'
            Path(dir_path).mkdir(parents=True, exist_ok=True)

            ds_sn = ds.split('/')[1]
            title = ds_sn + r' $\lambda$=' + str(l)

            runtime_vs_error(optimizers, fstar=fs, logscale='xy', title=title, path=f'{dir_path}/rve.lxy.png')
            inverse_error_vs_iterations(optimizers, fstar=fs, logscale='', title=title, path=f'{dir_path}/ivi.png')
            inverse_error_vs_iterations(optimizers, fstar=fs, logscale='x', title=title, path=f'{dir_path}/ivi.lx.png')


def main():
    ALL_DATASETS = ['datasets/a3a', 'datasets/colon-cancer', 'datasets/ionosphere', 'datasets/phishing']

    experiments(datasets=ALL_DATASETS, lambdas=[10], optimizers=[Armijo(1, .1, 1e-4), HeavyBall(1e-3, .9), Nesterov()])

if __name__ == '__main__':
    main()