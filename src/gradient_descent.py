
import numpy as np

def gradient_descent(X, y, lr=0.01, epochs=1000):
    m, n = X.shape
    theta = np.random.randn(n)

    for _ in range(epochs):
        predictions = X @ theta
        error = predictions - y
        gradient = (1/m) * (X.T @ error)
        theta = theta - lr * gradient

    return theta
