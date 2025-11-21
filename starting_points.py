import numpy as np

def random_far_from(x0, distance):
    p = x0.shape[0]
    dx = np.random.random(size=p)
    dx = dx / np.linalg.norm(dx) * distance
    return x0 + dx

def even(p):
    x = np.ones(p)
    for i in range(1, p, 2):
        x[i] *= -1
    return x

def odd(p):
    return even(p) * -1