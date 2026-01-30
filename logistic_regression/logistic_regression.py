import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score

def sigmoid(x):
    x = np.clip(x, -500, 500)
    return (1 / (1 + np.exp(-x)))

def Gradient_Ascent(theta , X , y , alpha = 0.001 , epochs = 300):
    for _ in range(epochs):
        for j in range(len(theta)):
            error = 0 
            for i in range(len(X)):
                h = X.dot(theta)
                error += (y[i][0] - sigmoid(h[i][0]))
            theta[j] += alpha* error

data = load_breast_cancer()
X = data.data
y = data.target
m , n = X.shape
new_x = np.ones(shape = (m,31))
for i in range(m):
    new_x[i] = np.append([1], X[i])
X = new_x
theta = np.ones(shape =(X.shape[1],1))
y = y.reshape(-1,1)

Gradient_Ascent(theta , X , y , 0.00075 , 50)
h = X.dot(theta)
res = np.array([0 if sigmoid(i) <= 0.5 else 1 for i in h])
print(accuracy_score(y, res))
