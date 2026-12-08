import numpy as np
from math import sqrt
from config import MY_DTYPE

def default_method(x0, distance):
    p = x0.shape[0]
    return x0 + np.ones(p, dtype=MY_DTYPE) * distance / sqrt(p)

def even_dx(p):
    dx = np.ones(p, dtype=MY_DTYPE)
    for i in range(1, p, 2):
        dx[i] *= -1
    return dx

def even_method(x0, distance):
    p = x0.shape[0]
    return x0 + even_dx(p) * distance / sqrt(p)

def odd_method(x0, distance):
    p = x0.shape[0]
    return x0 - even_dx(p) * distance / sqrt(p)

def random_method(x0, distance, seed=42):
    p = x0.shape[0]
    rng = np.random.default_rng(seed)
    dx = rng.standard_normal(p, dtype=MY_DTYPE)
    return x0 + dx / np.linalg.norm(dx, 2) * distance