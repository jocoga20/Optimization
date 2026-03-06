import numpy as np
from config import mydtype
from DescentMethod import DescentMethod
from tqdm import tqdm

class Nesterov(DescentMethod):
    def __init__(self):
        super().__init__()

    def descent(self, x0, f, g, eps, max_it, print_every = None):
        super().descent(x0, f, g, eps, max_it, print_every)
        square = lambda x: np.dot(x, x)
        norm2 = lambda x: np.sqrt(square(x))
        
        y = x0
        fy = f(x0)
        
        z = y + 1

        a0 = 1
        gy = g(y)
        alpha = norm2(y - z) / norm2(gy - g(z))

        it = 0

        for it in tqdm(range(max_it)):
            if square(gy) <= eps:
                break
            powj = np.array(1, dtype=mydtype)
            fy = f(y)
            gy = g(y)
            
            self.save_f(fy)
            self.after_save(print_every, it, fy, square(gy))

            while fy - f(y - alpha * gy / powj) < alpha * square(gy) / powj / 2:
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