from scipy.optimize import minimize
import numpy as np
from LogisticRegression import LogisticRegression

def lbfgsb(regression, x0, tol):
    r = minimize(fun=regression.loss, jac=regression.loss_gradient, x0=x0, tol=tol, method='L-BFGS-B')
    return r.x, r.fun