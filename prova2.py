import numpy as np

x = np.arange(10).reshape(5, 2)
print(x)
m = x.min(axis=0)
M = x.max(axis=0)

n = np.linalg.norm(x, axis=1, keepdims=True)
print(n)
print(x / n)