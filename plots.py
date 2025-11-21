import matplotlib.pyplot as plt

def error_in_time_plot(fk, fstar, runtime):
    plt.scatter(runtime , fk - fstar, s=4, marker='o')
    plt.xlabel('runtime (ns)')
    plt.ylabel(r'$f_k - f^*$')
    plt.title('runtime vs error')
    plt.yscale('log', base=10)
    plt.show()