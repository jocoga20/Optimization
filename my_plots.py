from pathlib import Path

import numpy as np
from tqdm import tqdm
from plots import runtime_vs_error, inverse_error_vs_iterations
from LogisticRegression import LogisticRegression
from config import MY_GTOL, MY_LAMBDA
from optimizers import Armijo, DescentMethod, HeavyBall, Nesterov
from utils import conjgrad

def make_path(path: str):
    Path(path).mkdir(parents=True, exist_ok=True)

def experiment(optimizers: list[DescentMethod], lambdas: list[float], datasets: list[str]):
    for ds in tqdm(datasets):
        lr = LogisticRegression.load_from_file(ds, 0)
        p = lr.feature_size()
        ds_simple_name = ds.split('/')[1]

        for lam in tqdm(lambdas):
            lr.lambda_ = lam
            fs = conjgrad(lr, np.zeros(p), 1e-20, show_actual_gtol=False).fun
            print(fs)

            for o in optimizers:
                o.reset()
                o.descent(np.zeros(p), lr.loss, lr.gradient, 1e-6, 10_000, pbar=False)

            for ls in ['', 'xy', 'y']:
                dir_path = f'plots/lam_{lam}/ds_{ds_simple_name}'
                make_path(f'{dir_path}/rve')
                make_path(f'{dir_path}/ivi')
                runtime_vs_error(optimizers, fstar=fs, logscale=ls, title=ds_simple_name, path=f'{dir_path}/rve/{ds_simple_name}_l{lam}_rve.{ls}.png')
                inverse_error_vs_iterations(optimizers, fs, ls, ds_simple_name, path=f'{dir_path}/ivi/{ds_simple_name}_l{lam}_ivi.{ls}.png')
        

experiment(
    [Armijo(1, .1, 1e-4), HeavyBall(1e-3, .9), Nesterov()],
    [0, 5e-7, 10],
    ['datasets/a3a', 'datasets/colon-cancer', 'datasets/ionosphere', 'datasets/phishing']
)
