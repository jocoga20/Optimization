import numpy as np
from Armijo import Armijo
from HeavyBall import HeavyBall
from LogisticRegression import LogisticRegression
from Nesterov import Nesterov
from config import mydtype
import plots
from utils import conjgrad

dss = ['a3a', 'colon-cancer', 'ionosphere', 'phishing']
opts = [Armijo(.1, .5, .1), HeavyBall(5e-4, .9), Nesterov()]

for ds in dss:
    print(ds)
    lr = LogisticRegression.load_from_file(f'datasets/{ds}')
    p = lr.feature_size()
    fs = float('inf')

    for opt in opts:
        print(opt.simple_name())
        opt.descent(x0=np.zeros(p, mydtype), f=lr.loss, g=lr.gradient, gtol=1e-4, max_it=2_000, tqdm=True)
        fs = min(min(opt.f_values), fs)
    
    _, fm = conjgrad(regression=lr, x0=np.zeros(p, mydtype), gtol=1e-10)
    fs = min(fs, fm)
    plots.runtime_vs_error(opts, fstar=0, logscale='xy', title=f'{ds} RvE', path=f'plots/{ds}.rve.svg')
    plots.inverse_error_vs_iterations(opts, fstar=fs, logscale='xy', title=f'{ds} IEvI', path=f'plots/{ds}.ivi.svg')

    for opt in opts:
        opt.reset()