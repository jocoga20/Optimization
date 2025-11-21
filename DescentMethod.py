from time import perf_counter

class DescentMethod:
    def __init__(self):
        self.f_values = []
        self.runtimes = []

    def descent(self, x0, f, g, eps, max_it):
        self.t0 = perf_counter()
    
    def parameter_notation(self, parameter):
        return format(str(parameter), 'e')

    def save_f(self, f_value):
        self.runtimes.append(perf_counter() - self.t0)
        self.f_values.append(f_value)
        
    def reset(self):
        self.f_values = []
        self.runtimes = []