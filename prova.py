import numpy as np
from tqdm import tqdm
import wandb

from LogisticRegression import LogisticRegression
from config import MY_GTOL
from optimizers import Armijo, DescentMethod, HeavyBall, Nesterov
from plots import runtime_vs_error, inverse_error_vs_iterations
from utils import conjgrad

opts = [Armijo(1, .1, 1e-4), HeavyBall(1e-3, 0.9), Nesterov()]

def ds_to_simple_name(x): return x.split('/')[1]

def run_all_opts_all_datasets_all_lambdas(datasets: list[str], opts: list[DescentMethod], lambdas: list[float]):
    for ds in tqdm(datasets):
        print(ds)
        lr = LogisticRegression.load_from_file(ds, 0).remove_constant_columns().standard_scaling()
        p = lr.feature_size()
        ds_sn = ds_to_simple_name(ds)
        fs = conjgrad(lr, np.zeros(p), MY_GTOL).fun
        for l in lambdas:
            lr.lambda_ = l
            for o in opts:
                o.reset()
                o.descent(x0=np.zeros(p), f=lr.loss, g=lr.gradient, gtol=MY_GTOL, max_it=10_000)
                print(lr.accuracy(o.best_xk), o.best_fk)

            continue
            for o in opts:
                run = wandb.init(entity='marcopaglio-universit-di-firenze', project='OTML', name=f'{ds_sn} {o.simple_name()}',
                                 config={'dataset': ds, 'lambda': l, 'optimizer': o.simple_name(), 'reg': 'l1'} | o.get_dict()
                                 )
                for i, (r, f) in enumerate(zip(o.runtimes, o.fks), 1):
                    wandb.log({'f_k-f*': f-fs, 'time_ns': r, '1/(f_k-f*)': 1/(f-fs)}, step=i)
                run.finish()
                

run_all_opts_all_datasets_all_lambdas(
    ['datasets/a3a', 'datasets/colon-cancer', 'datasets/ionosphere', 'datasets/phishing'],
    [Armijo(1, .1, 1e-4), HeavyBall(1e-3, .9), Nesterov()],
    [1]
)