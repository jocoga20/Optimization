import numpy as np
from config import mydtype
from DescentMethod import DescentMethod

class Nesterov(DescentMethod):
    def __init__(self):
        super().__init__()

    def descent(self, x0, f, g, gtol, max_it, print_every = None, pbar = False):
        super().descent(x0, f, g, gtol, max_it, print_every, pbar)
        y = x0
        fy = f(x0)
        z = y + 1
        while fy == f(z):
            z += 1

        a0 = 1
        gy = g(y)
        alpha = np.linalg.norm(y - z, 2) / np.linalg.norm(gy - g(z), 2)
        gtol **= 2

        for it in self.get_iterator(max_it):
            fy = f(y)
            gy = g(y)
            g2 = np.dot(gy, gy)
            if g2 <= gtol:
                break

            alpha = np.array(alpha, dtype=mydtype)
    
            while fy - f(y - alpha * gy) < alpha / 2 * g2:
                alpha /= 2

            x1 = y - alpha * gy
            a1 = (1 + np.sqrt(4*a0*a0 + 1)) / 2
            y = x1 + (a0 - 1) * (x1 - x0) / a1

            a0 = a1
            x0 = x1

            self.save_f(fy)
            self.after_save(print_every, it, fy, g2**0.5)
        
        print(f'last gtol: {g2**0.5}')

        return y
    
    def simple_name(self):
        return 'NAG'
    
    def __str__(self):
        return f'NAG'