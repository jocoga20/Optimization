import matplotlib.pyplot as plt
from numpy import array

def runtime_vs_error(fk, fstar, runtime):
    plt.scatter(runtime , fk - fstar, s=4, marker='o')
    plt.xlabel('runtime (ns)')
    plt.ylabel(r'$f_k - f^*$')
    plt.title('runtime vs error')
#    plt.xscale('log', base=10)
#    plt.yscale('log', base=10)
    plt.show()

def reverse_error_vs_iterations(fk, fstar):
    its = array(list(range(len(fk))))
    plt.scatter(1/(fk - fstar), its, s=4, marker='o')
    plt.xlabel(r'$(f_k - f^*)^{-1}$')
    plt.ylabel('Iterations')
    plt.title('1/error vs iterations')
    plt.xscale('log', base=10)
    plt.show()
