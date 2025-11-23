import numpy as np

from DescentMethod import DescentMethod

class Armijo(DescentMethod):
    def __init__(self, init_step, shrink_factor, slope):
        super().__init__()
        self.init_step = init_step
        self.shrink_factor = shrink_factor
        self.slope = slope

    def descent(self, x0, f, g, eps, max_it, print_every = None):
        super().descent(x0, f, g, eps, max_it, print_every)
        fx = f(x0)
        gx = g(x0)
        g2 = np.dot(gx, gx)

        for it in range(int(max_it)):
            if g2 <= eps:
#                print('Gradient condition arrest.')
                return x0
            alpha = self.init_step
            fx1 = f(x0 - alpha * gx)
            while fx1 > fx - self.slope * alpha * g2:
                alpha *= self.shrink_factor
                fx1 = f(x0 - alpha * gx)
            self.save_f(fx1)
            x0 -= alpha * gx
            fx = fx1
            gx = g(x0)
            g2 = np.dot(gx, gx)
            self.after_save(print_every, it, fx, g2)
        
#        print('Iteration limit reached.')
        return x0
    
    def __str__(self):
        return f'AGD(a={self.init_step}, sr={self.shrink_factor}, sl={self.slope})'