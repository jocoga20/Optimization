import numpy as np
from DescentMethod import DescentMethod

class HeavyBall(DescentMethod):
    def __init__(self, alpha, beta):
        super().__init__()
        self.alpha = alpha
        self.beta = beta

    def descent(self, x0, f, g, gtol, max_it, print_every = None, tqdm = False):
        super().descent(x0, f, g, gtol, max_it, print_every, tqdm)
        gx = g(x0)
        x1 = x0 - self.alpha * gx
        gn = np.linalg.norm(gx)

        for it in self.get_iterator(max_it):
            if gn <= gtol:
                break
            x0 = x1 - self.alpha * g(x1) + self.beta * (x1 - x0)
            x1, x0 = x0, x1
            
            fx = f(x1)
            gx = g(x1)
            gn = np.linalg.norm(gx)
            self.save_f(fx)
            self.after_save(print_every, it, fx, gn)

        return x1
    
    def simple_name(self):
        return 'HB'
    
    def __str__(self):
        return f'HB(a={self.alpha}, b={self.beta})'