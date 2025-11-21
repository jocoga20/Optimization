from scipy.optimize import minimize
import numpy as np

def lbfgsb(regression, x0, tol) -> tuple[np.ndarray, np.generic]:
    r = minimize(fun=regression.loss, jac=regression.loss_gradient, x0=x0, tol=tol, method='L-BFGS-B')
    return r.x, r.fun