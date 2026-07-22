from scipy.optimize import minimize
import numpy as np
from LogisticRegression import LogisticRegression

def lbfgsb(regression: LogisticRegression, x0, gtol) -> tuple[np.ndarray, np.generic]:
    r = minimize(fun=regression.loss, jac=regression.gradient, x0=x0, method='L-BFGS-B', options={'gtol': gtol})
    return r.x, r.fun

def conjgrad(regression: LogisticRegression, x0, gtol) -> tuple[np.ndarray, np.generic]:
    r = minimize(fun=regression.loss, jac=regression.gradient, x0=x0, method='CG', options={'gtol': gtol, 'norm': 2})
    print(f'CG gtol: {np.linalg.norm(r.jac, 2)}')
    return r.x, r.fun