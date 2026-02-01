import matplotlib.pyplot as plt
import numpy as np

def set_logscale(logscale):
    if 'x' in logscale:
        plt.xscale('log', base=10)
    if 'y' in logscale:
        plt.yscale('log', base=10)

def finish_scatter_plot(xlabel, ylabel, title, logscale):
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    set_logscale(logscale)
    plt.legend()
    plt.show()

def runtime_vs_error(optimizers, fstar, logscale='', title='runtime vs error', ):
    for o in optimizers:
        fk = o.f_values
        runtimes = o.runtimes
        plt.scatter(runtimes , fk - fstar, s=4, marker='o', label=str(o))
    finish_scatter_plot(xlabel='runtime (ns)', ylabel=r'$f_k - f^*$', title=title, logscale=logscale)

def inverse_error_vs_iterations(optimizers, fstar, logscale='', title='1/error vs iterations'):
    for o in optimizers:
        fk = o.f_values
        its = np.array(list(range(len(fk))))
        plt.scatter(1/(fk - fstar), its, s=4, marker='o', label=str(o))
    finish_scatter_plot(xlabel=r'$(f_k - f^*)^{-1}$', ylabel='Iterations', title=title, logscale=logscale)
