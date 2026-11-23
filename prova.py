import numpy as np

from Armijo import Armijo
from LogisticRegression import LogisticRegression
from utils import conjgrad
from config import mydtype

for ds in ['datasets/a3a', 'datasets/colon-cancer', 'datasets/ionosphere', 'datasets/phishing']:
    lr = LogisticRegression.load_from_file(ds, regularizer_constat=1e-5)
    p = lr.feature_size()
    xs, fs = conjgrad(regression=lr, x0=np.zeros(p, dtype=mydtype), gtol=1e-16)
    print(ds)
    print(lr.accuracy(xs))
    print(lr.loss(xs, separate_loss=True), end='\n\n')