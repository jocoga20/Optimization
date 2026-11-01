import numpy as np
import sys
from Dataset import Dataset

np.set_printoptions(threshold=sys.maxsize)
X = Dataset.load_from_file('datasets/a3a').X
X1 = np.cov(X.T) ** -1
print(X1)