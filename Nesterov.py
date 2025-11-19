import numpy as np

from DescentMethod import DescentMethod

class Nesterov(DescentMethod):
    def __init__(self):
        super().__init__()

    def descent(self, x0, f, g, eps, max_it):
        super().descent(x0, f, g, eps, max_it)
        square = lambda x: np.dot(x, x)
        norm2 = lambda x: square(x) ** 0.5
        it = 0
        
        y = x0
        fy = f(x0)
        
        z = y + 1

        a0 = 1
        gy = g(y)
        alpha = norm2(y - z) / norm2(gy - g(z))

        while square(gy) > eps:
            if it == max_it:
                print('Ending for MAX IT')
                return y
            j = 0
            fy = f(y)
            gy = g(y)
            
            if it % 1000==0:
                print(f'Loss: {fy} g2: {square(gy)}')
            self.save_f(fy)
            while fy - f(y - alpha * gy / np.pow(2, j)) < alpha * square(gy) / np.pow(2, j+1):
                j += 1

            alpha /= 2 ** j
            x1 = y - alpha * gy
            a1 = (1 + (4*a0*a0 + 1)**0.5)/2
            y = x1 + (a0 - 1) * (x1 - x0) / a1

            a0, a1 = a1, a0
            x0, x1 = x1, x0

            it += 1            
            
        print(f'{it}/{max_it}')
        return y
    
    def __str__(self):
        return f'NAG'