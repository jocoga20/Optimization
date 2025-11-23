import numpy as np

from DescentMethod import DescentMethod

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

        for it in range(int(max_it)):
            if square(gy) <= eps:
#                print('Gradient condition arrest.')
                return y
            j = 0
            fy = f(y)
            gy = g(y)
            
            self.save_f(fy)
            self.after_save(print_every, it, fy, square(gy))
            while fy - f(y - alpha * gy / np.pow(2, j)) < alpha * square(gy) / np.pow(2, j+1):
                j += 1

            alpha /= 2 ** j
            x1 = y - alpha * gy
            a1 = (1 + (4*a0*a0 + 1)**0.5)/2
            y = x1 + (a0 - 1) * (x1 - x0) / a1

            a0, a1 = a1, a0
            x0, x1 = x1, x0 
            
#        print('Iteration limit reached.')
        return y
    
    def __str__(self):
        return f'NAG'