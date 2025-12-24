import os

from Armijo import Armijo
from HeavyBall import HeavyBall
from Nesterov import Nesterov
from plots import inverse_error_vs_iterations, runtime_vs_error

opts = [Armijo(.1, .5, .1), HeavyBall(5e-4, .9), Nesterov()]

for ds in os.listdir('datasets'):
    for opt in opts:
        opt.load_run(f'runs/{ds}.{opt}')
    
    inverse_error_vs_iterations(opts, 0, ds, 'xy')

    for opt in opts:
        opt.reset()