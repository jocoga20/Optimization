import matplotlib.pyplot as plt

def error_in_time_plot(fk, fstar, runtime):
    plt.scatter(runtime, fk - fstar, s=4, marker='o')
    plt.xlabel('runtime (ns)')
    plt.ylabel(r'$f_k - f^*$')
    plt.title('runtime vs error')
    plt.show()

import numpy as np

xs = np.linspace(0, 100, 1000)
ys = np.exp(xs)

error_in_time_plot(ys, 1, xs)