from typing import Literal

import matplotlib.pyplot as plt
import numpy as np

from DescentMethod import DescentMethod

def set_logscale(logscale):
    if 'x' in logscale:
        plt.xscale('log', base=10)
    if 'y' in logscale:
        plt.yscale('log', base=10)

def finish_scatter_plot(xlabel, ylabel, title, logscale, path=None):
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    set_logscale(logscale)
    plt.grid(True)
    plt.legend()
    
    if path is None:
        plt.show()
    else:
        print(f'Saving plot to \'{path}\'')
        plt.savefig(path)

def runtime_vs_error(optimizers: list[DescentMethod], fstar=0., logscale='', title='runtime vs error', path=None):
    plt.clf()
    for o in optimizers:
        plt.scatter(o.runtimes , np.array(o.f_values) - fstar, s=4, marker='o', label=str(o))
    finish_scatter_plot(xlabel='runtime (ns)', ylabel=r'$f_k - f^*$', title=title, logscale=logscale, path=path)

def inverse_error_vs_iterations(optimizers: list[DescentMethod], fstar=0., logscale='', title='1/error vs iterations', path=None):
    plt.clf()
    for o in optimizers:
        fk = np.array(o.f_values)
        its = np.arange(len(fk))
        plt.scatter(1/(fk - fstar), its, s=4, marker='o', label=str(o))
    finish_scatter_plot(xlabel=r'$(f_k - f^*)^{-1}$', ylabel='Iterations', title=title, logscale=logscale, path=path)
