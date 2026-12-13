import matplotlib.pyplot as plt
import numpy as np

from optimizers import DescentMethod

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
        plt.savefig(path, dpi=250)


def runtime_vs_error(
    optimizers: list[DescentMethod],
    fstar=0.,
    logscale='',
    title='runtime vs error',
    path=None,
    iterations: bool = False,
    xlabel: str = 'runtime (ns)',
    ylabel: str = r'$f_k - f^*$'
):
    plt.clf()
    for o in optimizers:
        plt.scatter(list(range(len(o.fks))) if iterations else o.runtimes, np.array(o.fks) - fstar, s=2, marker='o', label=str(o))
    finish_scatter_plot(xlabel='k' if iterations else xlabel, ylabel=ylabel, title=title, logscale=logscale, path=path)

def inverse_error_vs_iterations(optimizers: list[DescentMethod], fstar=0., logscale='', title='1/error vs iterations', path=None):
    plt.clf()
    for o in optimizers:
        fk = np.array(o.fks)
        plt.scatter(1 / (fk - fstar), np.arange(1, len(fk)+1), s=2, marker='o', label=str(o))
    finish_scatter_plot(xlabel=r'$(f_k - f^*)^{-1}$', ylabel='k', title=title, logscale=logscale, path=path)
