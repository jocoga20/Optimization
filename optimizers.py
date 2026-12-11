import numpy as np
from time import perf_counter
from tqdm import tqdm
from config import MY_DTYPE

class DescentMethod:
    def __init__(self):
        self.reset()

    def after_save(self, print_every, it, fx, g2):
        if print_every is not None and it % print_every == 0:
            self.print_log(fx, g2)

    def print_log(self, fx, g2):
        print(f'Loss: {fx}, g2: {g2}')
        
    def descent(self, x0, f, g, gtol, max_it, print_every = None, pbar = False):
        self.t0 = perf_counter()
    
    def parameter_notation(self, parameter):
        return format(str(parameter), 'e')

    def record_iteration(self, xk, fk):
        self.runtimes.append(perf_counter() - self.t0)
        self.fks.append(fk)
        if fk < self.best_fk:
            self.best_fk = fk
            self.best_xk = xk
        
    def reset(self):
        self.runtimes = []
        self.fks = []
        self.best_xk = None
        self.best_fk = float('inf')
    
    def save_run(self, path):
        np.save(path+'.fks.npy', self.fks, allow_pickle=False)
        np.save(path+'.runtimes.npy', self.runtimes, allow_pickle=False)
    
    def load_run(self, path):
        self.fks = np.load(path+'.fks.npy', allow_pickle=False)
        self.runtimes = np.load(path+'.runtimes.npy', allow_pickle=False)
    
    def get_iterator(self, max_it, pbar):
        iterator = range(int(max_it))
        if pbar:
            if isinstance(pbar, str):
                iterator = tqdm(iterator, desc=pbar)
            else:
                iterator = tqdm(iterator)
        return iterator

    def get_dict(self): pass

class Armijo(DescentMethod):
    def __init__(self, init_step, shrink_factor, slope):
        super().__init__()
        self.init_step = init_step
        self.shrink_factor = shrink_factor
        self.slope = slope

    def descent(self, x0, f, g, gtol, max_it, print_every = None, pbar = False):
        super().descent(x0, f, g, gtol, max_it, print_every, pbar)
        fx = f(x0)
        gx = g(x0)
        gn = np.linalg.norm(gx, 2)

        for it in self.get_iterator(max_it, pbar):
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
            gn = np.linalg.norm(gx, 2)
            self.record_iteration(x0, fx)
            self.after_save(print_every, it, fx, gn)
        
        return x0
    
    def simple_name(self):
        return 'GD'

    def __str__(self):
        return f'GD(a={self.init_step}, sr={self.shrink_factor}, sl={self.slope})'

    def get_dict(self):
        return {'alpha': self.init_step, 'shrink': self.shrink_factor, 'slope': self.slope}
        

class HeavyBall(DescentMethod):
    def __init__(self, alpha, beta):
        super().__init__()
        self.alpha = alpha
        self.beta = beta

    def descent(self, x0, f, g, gtol, max_it, print_every = None, pbar = False):
        super().descent(x0, f, g, gtol, max_it, print_every, pbar)
        gx = g(x0)
        x1 = x0 - self.alpha * gx
        gn = np.linalg.norm(gx, 2)

        for it in self.get_iterator(max_it, pbar):
            if gn <= gtol:
                break
            x0 = x1 - self.alpha * g(x1) + self.beta * (x1 - x0)
            x1, x0 = x0, x1
            
            fx = f(x1)
            gx = g(x1)
            gn = np.linalg.norm(gx, 2)
            self.record_iteration(x1, fx)
            self.after_save(print_every, it, fx, gn)

        return x1
    
    def simple_name(self):
        return 'HB'
    
    def __str__(self):
        return f'HB(a={self.alpha}, b={self.beta})'

    def get_dict(self):
        return {'alpha': self.alpha, 'beta': self.beta}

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

        for it in self.get_iterator(max_it, pbar):
            g2 = np.dot(gy, gy)
            if g2 <= gtol:
                break

            alpha = np.array(alpha, dtype=MY_DTYPE)
    
            while fy - f(y - alpha * gy) < alpha / 2 * g2:
                alpha /= 2

            x1 = y - alpha * gy
            a1 = (1 + np.sqrt(4*a0*a0 + 1)) / 2
            y = x1 + (a0 - 1) * (x1 - x0) / a1

            a0 = a1
            x0 = x1

            fy = f(y)
            gy = g(y)

            self.record_iteration(y, fy)
            self.after_save(print_every, it, fy, g2**0.5)

        return y
    
    def simple_name(self):
        return 'NAG'
    
    def __str__(self):
        return f'NAG'

    def get_dict(self):
        return dict()