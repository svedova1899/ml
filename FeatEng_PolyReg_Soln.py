import numpy as np
import matplotlib.pyplot as plt
from utils.lab_utils_multi import *
np.set_printoptions(precision=2)

x = np.arange(0, 20, 1)
x_test = np.arange(0.5, 19, 1)
# y = 1+ x**2
# y = 3*x**2 + 2*x + 5
# y = np.sqrt(x)
y = np.cos(x/2)
degree = 3
# X= x**2
# X = np.c_[x, x**2, x**3]
# X= np.sqrt(x)
# X= np.c_[tuple(x**p for p in range(1, degree+1))].astype(float)
# X = X.reshape(-1,1)
# X = zscore_normalize_features(X)
# model_w, model_b = run_gradient_descent_feng(X,y,iterations=100000, alpha = 0.1)
for degree in (3, 7, 13):
    powers = np.arange(1, degree + 1)         
    X = x[:, None] ** powers        
    mu, sigma = X.mean(axis=0), X.std(axis=0)

    w, b = run_gradient_descent_feng((X - mu) / sigma, np.cos(x/2), 100000, 0.1)

    pred = (x_test[:, None] ** powers - mu) / sigma @ w + b
    print(degree, "Стоимость на новых данных:", np.mean((pred - np.cos(x_test/2))**2) / 2)
# plt.scatter(x, y, marker='x', c='r', label="Actual Value")
# plt.title("Added x**2 feature")
# plt.plot(x, X@model_w+model_b, label="Predicted Value")
# plt.xlabel("X")
# plt.ylabel("y")
# plt.legend()
# plt.show()