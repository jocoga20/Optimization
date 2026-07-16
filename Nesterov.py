import numpy as np
from config import mydtype
from DescentMethod import DescentMethod

class Nesterov(DescentMethod):
    def __init__(self):
        super().__init__()

    def descent(self, x0, f, g, gtol, max_it, print_every = None, tqdm = False):
        super().descent(x0, f, g, gtol, max_it, print_every, tqdm)
        y = x0
        fy = f(x0)
        z = y + 1

        a0 = 1
        gy = g(y)
        alpha = np.linalg.norm(y - z) / np.linalg.norm(gy - g(z))
        g2 = np.dot(gy, gy)
        gtol **= 2

        for it in self.get_iterator(max_it):
            if g2 <= gtol:
                break
            powj = np.array(1, dtype=mydtype)
            fy = f(y)
            gy = g(y)
            g2 = np.dot(gy, gy)
            
            self.save_f(fy)
            self.after_save(print_every, it, fy, g2**0.5)
    
            for _ in range(62):         # avoids powj overflow (float64)
                if fy - f(y - alpha * gy / powj) >= alpha * g2 / powj / 2:
                    break
                powj *= 2

            alpha /= powj
            x1 = y - alpha * gy
            a1 = (1 + (4*a0*a0 + 1)**0.5)/2
            y = x1 + (a0 - 1) * (x1 - x0) / a1

            a0, a1 = a1, a0
            x0, x1 = x1, x0 

        return y
    
    def simple_name(self):
        return 'NAG'
    
    def __str__(self):
        return f'NAG'