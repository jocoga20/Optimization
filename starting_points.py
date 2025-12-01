import numpy as np
from math import sqrt

def even_dx(p):
    dx = np.ones(p)
    for i in range(1, p, 2):
        dx[i] *= -1
    return dx

def even_method(x0, distance):
    p = x0.shape[0]
    return x0 + even_dx(p) * distance / sqrt(p)

def odd_method(x0, distance):
    p = x0.shape[0]
    return x0 - even_dx(p) * distance / sqrt(p)

def random_method(x0, distance):
    p = x0.shape[0]
    dx = np.random.random(p)
    return x0 + dx / np.linalg.norm(dx) * distance