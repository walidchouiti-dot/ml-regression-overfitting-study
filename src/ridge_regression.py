
import numpy as np

def ridge_regression(X, y, alpha=1.0):
    n = X.shape[1]
    I = np.eye(n)
    theta = np.linalg.inv(X.T @ X + alpha * I) @ X.T @ y
    return theta
