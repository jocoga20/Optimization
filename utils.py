from scipy.optimize import minimize

def lbfgsb(regression, x0, tol):
    return minimize(fun=regression.loss, jac=regression.loss_gradient, x0=x0, tol=tol)