import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("SalaryMulti.csv")
# print(df.head())

X = df[[
    "Total Experience",
    "Team Lead Experience",
    "Project Manager Experience",
    "Certifications"
]].to_numpy()
m = df.shape[0]
X = np.hstack((np.ones((m, 1)), X))
y = df.Salary.to_numpy()
theta = np.zeros(shape=(X.shape[1],1))

def Gradient_Descent(theta , X , y , alpha , epoches):
    for _ in range(epoches):
        h = X.dot(theta)                  
        for j in range(len(theta)):
            gradient = 0
            for i in range(len(y)):
                gradient += (h[i][0] - y[i]) * X[i][j]
                
            gradient = gradient / len(y)
            theta[j] = theta[j] - alpha * gradient
            
    return theta
alpha = 0.01
epochs = 300
theta = Gradient_Descent(theta, X, y, alpha, epochs)

