import numpy as np
from DescentMethod import DescentMethod

class Armijo(DescentMethod):
    def __init__(self, init_step, shrink_factor, slope):
        super().__init__()
        self.init_step = init_step
        self.shrink_factor = shrink_factor
        self.slope = slope

    def descent(self, x0, f, g, gtol, max_it, print_every = None, tqdm = False):
        super().descent(x0, f, g, gtol, max_it, print_every, tqdm)
        fx = f(x0)
        gx = g(x0)
        gn = np.linalg.norm(gx)

        for it in self.get_iterator(max_it):
            if gn <= gtol:
                break
            
            alpha = self.init_step
            fx1 = f(x0 - alpha * gx)

            while fx1 > fx - self.slope * alpha * gn:
                alpha *= self.shrink_factor
                fx1 = f(x0 - alpha * gx)

            x0 -= alpha * gx
            fx = fx1
            gx = g(x0)
            gn = np.linalg.norm(gx)
            self.save_f(fx)
            self.after_save(print_every, it, fx, gn)
        
        return x0
    
    def simple_name(self):
        return 'AGD'

    def __str__(self):
        return f'AGD(a={self.init_step}, sr={self.shrink_factor}, sl={self.slope})'