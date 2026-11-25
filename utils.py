from scipy.optimize import minimize
import numpy as np
from LogisticRegression import LogisticRegression

def find_constant_columns(X: np.array):
    return np.where(np.all(X == X[0], axis=0))[0]

def lbfgsb(regression: LogisticRegression, x0: np.array, gtol: float, show_actual_gtol: bool = False) -> tuple[np.ndarray, np.generic]:
    r = minimize(fun=regression.loss, jac=regression.gradient, x0=x0, method='L-BFGS-B', options={'gtol': gtol})
    if show_actual_gtol:
        print(f'actual gtol: {np.linalg.norm(r.jac, 2)}')
    return r

def conjgrad(regression: LogisticRegression, x0: np.array, gtol: float, show_actual_gtol: bool = False) -> tuple[np.ndarray, np.generic]:
    r = minimize(fun=regression.loss, jac=regression.gradient, x0=x0, method='CG', options={'gtol': gtol, 'norm': 2})
    if show_actual_gtol:
        print(f'actual gtol: {np.linalg.norm(r.jac, 2)}')
    return r