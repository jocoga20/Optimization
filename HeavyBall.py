import numpy as np

from DescentMethod import DescentMethod

class HeavyBall(DescentMethod):
    def __init__(self, alpha, beta):
        super().__init__()
        self.alpha = alpha
        self.beta = beta

    def descent(self, x0, f, g, eps, max_it, print_every = None):
        super().descent(x0, f, g, eps, max_it, print_every)
        gx = g(x0)
        x1 = x0 - self.alpha * gx
        g2 = np.dot(gx, gx)

        for it in range(int(max_it)):
            if g2 <= eps:
#                print('Gradient condition arrest.')
                return x1
            x0 = x1 - self.alpha * g(x1) + self.beta * (x1 - x0)
            x1, x0 = x0, x1
            
            fx = f(x1)
            self.save_f(fx)
            gx = g(x1)
            g2 = np.dot(gx, gx)
            self.after_save(print_every, it, fx, g2)

#        print('Iteration limit reached.')
        return x1
    
    def __str__(self):
        return f'HB(a={self.alpha}, b={self.beta})'