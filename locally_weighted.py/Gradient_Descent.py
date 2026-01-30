import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def GradientDescent(theta, X, y, x, tau=0.1, alpha=0.01, epochs=300):
    for _ in range(epochs):
        for j in range(len(theta)):
            error = 0
            for i in range(len(X)):
                h = X.dot(theta)
                weight = np.exp(((-(X[i][0] - x)**2) / (2 * (tau*tau))))
                error += weight * (h[i][0] - y[i][0]) * (X[i][0])
            theta[j] -= alpha * error
            
