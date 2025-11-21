import matplotlib.pyplot as plt

def error_in_time_plot(fk, fstar, runtime):
    plt.scatter(runtime , fk - fstar, s=4, marker='o')
    plt.xlabel('runtime (ns)')
    plt.ylabel(r'$f_k - f^*$')
    plt.title('runtime vs error')
    plt.show()

import numpy as np

xs = np.linspace(0, 2e9, 1000)
ys = np.exp(xs)

from time import perf_counter_ns as timer

t0 = timer()

for _ in range(100):
    x = 2**3

t1 = timer()
dt = t1 - t0
print(dt * 1e-9)