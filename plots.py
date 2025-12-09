import matplotlib.pyplot as plt
import numpy as np

def runtime_vs_error(optimizers, fstar, logscale=2):
    for o in optimizers:
        fk = o.f_values
        runtimes = o.runtimes
        plt.scatter(runtimes , fk - fstar, s=4, marker='o', label=str(o))
    
    plt.xlabel('runtime (ns)')
    plt.ylabel(r'$f_k - f^*$')
    plt.title('runtime vs error')
    if logscale > 0:
        plt.xscale('log', base=10)
        if logscale > 1:
            plt.yscale('log', base=10)
    plt.show()

def reverse_error_vs_iterations(fk, fstar, xlogscale=False):
    its = np.array(list(range(len(fk))))
    maxit = 10_000
    mits = np.linspace(-10, maxit, maxit*10)

    plt.scatter(mits, 500*np.sqrt(mits), s=4, marker='o', label='exp(k)')
    plt.scatter(1/(fk - fstar), its, s=4, marker='o', label='1 / error')
    plt.xlim(1e-4, maxit*2)

    plt.xlabel(r'$(f_k - f^*)^{-1}$')
    plt.ylabel('Iterations')
    plt.title('1/error vs iterations')

    if xlogscale:
        plt.xscale('log', base=10)

    plt.legend()
    plt.show()
