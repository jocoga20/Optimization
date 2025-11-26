from time import perf_counter

class DescentMethod:
    def __init__(self):
        self.f_values = []
        self.runtimes = []
    
    def after_save(self, print_every, it, fx, g2):
        if print_every is not None and it % print_every == 0:
            self.print_log(fx, g2)

    def print_log(self, fx, g2):
        print(f'Loss: {fx}, g2: {g2}')
        
    def descent(self, x0, f, g, eps, max_it, print_every):
        self.t0 = perf_counter()
        it = 1

        vars, g2 = self.step(vars)
        while g2 > eps and it < max_it:
            vars, g2 = self.step(vars)
            it += 1

    def parameter_notation(self, parameter):
        return format(str(parameter), 'e')

    def save_f(self, f_value):
        self.runtimes.append(perf_counter() - self.t0)
        self.f_values.append(f_value)
        
    def reset(self):
        self.f_values = []
        self.runtimes = []