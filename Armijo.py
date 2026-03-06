import numpy as np
from tqdm import tqdm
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
        it = 0

        for it in tqdm(range(max_it)):
            if g2 <= eps:
                break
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
        
        return x0
    
    def simple_name(self):
        return 'AGD'

    def __str__(self):
        return f'AGD(a={self.init_step}, sr={self.shrink_factor}, sl={self.slope})'