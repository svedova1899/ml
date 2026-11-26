import numpy as np
import matplotlib.pyplot as plt
# A: два дома (основной набор из лабы)
x_a = np.array([1.0, 2.0])
y_a = np.array([300.0, 500.0])

# B: шесть домов (точки не лежат на одной прямой)
x_b = np.array([1.0, 1.7, 2.0, 2.5, 3.0, 3.2])
y_b = np.array([250.0, 300.0, 480.0, 430.0, 630.0, 730.0])

def compute_cost(x, y, w, b):
    m=x.shape[0]
    cost_sum = 0
    for i in range(m):
        f_wb= w*x[i]+b
        cost = (f_wb-y[i])**2
        cost_sum = cost_sum+cost
        total_cost=(1 / (2 * m)) * cost_sum  
        return total_cost
print(compute_cost(x_a, y_a, 200, 100))   
print(compute_cost(x_a, y_a, 100, 100))   
print(compute_cost(x_a, y_a, 200, 0)) 
print(compute_cost(x_a, y_a, 0, 0))     