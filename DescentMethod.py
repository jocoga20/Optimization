from time import perf_counter
import numpy as np
from tqdm import tqdm

class DescentMethod:
    def __init__(self):
        self.f_values = []
        self.runtimes = []

    def after_save(self, print_every, it, fx, g2):
        if print_every is not None and it % print_every == 0:
            self.print_log(fx, g2)

    def print_log(self, fx, g2):
        print(f'Loss: {fx}, g2: {g2}')
        
    def descent(self, x0, f, g, gtol, max_it, print_every = None, pbar = False):
        self.t0 = perf_counter()
        self.pbar = pbar
    
    def parameter_notation(self, parameter):
        return format(str(parameter), 'e')

    def save_f(self, f_value):
        self.runtimes.append(perf_counter() - self.t0)
        self.f_values.append(f_value)
        
    def reset(self):
        self.f_values = []
        self.runtimes = []
    
    def save_run(self, path):
        np.save(path+'.fvalues.npy', self.f_values, allow_pickle=False)
        np.save(path+'.runtimes.npy', self.runtimes, allow_pickle=False)
    
    def load_run(self, path):
        self.f_values = np.load(path+'.fvalues.npy', allow_pickle=False)
        self.runtimes = np.load(path+'.runtimes.npy', allow_pickle=False)
    
    def get_iterator(self, max_it):
        iterator = range(int(max_it))
        if self.pbar:
            iterator = tqdm(iterator)
        return iterator