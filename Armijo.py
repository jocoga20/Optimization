import numpy as np

from DescentMethod import DescentMethod

class Armijo(DescentMethod):
    def __init__(self, init_step, shrink_factor, slope):
        super().__init__()
        self.init_step = init_step
        self.shrink_factor = shrink_factor
        self.slope = slope

    def descent(self, x0, f, g, eps, max_it):
        super().descent(x0, f, g, eps, max_it)
        fx = f(x0)
        gx = g(x0)
        g2 = np.dot(gx, gx)
        it = 0

        while g2 > eps:
            if it == max_it:
                print('Ending for MAX IT')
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
            
            if it % 1000==0:
                print(f'Loss: {fx} g2: {g2}')
            it += 1
        
        print(f'{it}/{max_it}')
        return x0
    
    def __str__(self):
        return f'AGD(a={self.init_step}, sr={self.shrink_factor}, sl={self.slope})'