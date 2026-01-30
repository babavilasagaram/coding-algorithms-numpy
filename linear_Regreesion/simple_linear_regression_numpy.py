import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt

df = pd.read_csv("score_updated.csv")
# print(df.head())

# plt.scatter(x = "Hours", y = "Scores" , data=df)
# plt.show()
print(df.shape)

def cost_function(data, theta1, theta2):
    total_error = 0
    for i in range(len(data)):
        x = data.iloc[i].Hours
        y = data.iloc[i].Scores
        total_error += (y - (theta1 * x + theta2))** 2
    return total_error / (len(data))    

# we can compute the cost through random values
# print(cost_function(df , 0 , 1))      
    
def gradient_function(theta1_now , theta2_now , alpha , data) :
    theta1_gradient = 0
    theta2_gradient = 0
    error = 0
    for i in range(len(data)):
        x = data.iloc[i].Hours
        y = data.iloc[i].Scores
        error = ((theta1_now * x + theta2_now) - y) 
        theta1_gradient += error * x
        theta2_gradient += error 
    
    theta1_now = theta1_now - (alpha * (theta1_gradient / len(data) ))
    theta2_now = theta2_now - (alpha * (theta2_gradient / len(data)))
    return theta1_now , theta2_now

theta1 = 0
theta2 = 0
alpha = 0.01
epochs = 100

for _ in range(epochs):
    theta1 , theta2 = gradient_function(theta1 , theta2 , alpha , df)

print(theta1 , theta2)

plt.scatter(x="Hours" , y = "Scores" , data=df)  
plt.plot(list(range(1, 10)) , [theta1 * x + theta2 for x in range(1 , 10)] , color = "red")
plt.show()

