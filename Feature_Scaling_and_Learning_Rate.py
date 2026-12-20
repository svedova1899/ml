import numpy as np
import matplotlib.pyplot as plt
from utils.lab_utils_multi import *
np.set_printoptions(precision=2)

X_train, y_train = load_house_data()
X_features = ['size(sqft)', 'bedrooms', 'floors', 'age']

X_min = np.min(X_train, axis=0)
X_max = np.max(X_train, axis=0)
X_mean = np.mean(X_train, axis=0)
X_std = np.std(X_train, axis=0)

for name, mn, mx, mean, std in zip(X_features, X_min, X_max, X_mean, X_std):
    print(f"{name:15s}, min={mn:.2f}, max={mx:.2f}, mean={mean:.2f}, std={std:.2f}")

fig, ax = plt.subplots(1, len(X_features), figsize=(16, 4), sharey=True)
for i in range(len(ax)):
    ax[i].scatter(X_train[:,i], y_train)
    ax[i].set_xlabel(X_features[i])
ax[0].set_ylabel("Price")
plt.show()

def compute_cost(X, y, w, b): 
    m = X.shape[0]
    f_wb= X@w +b
    err = f_wb - y
    return np.sum(err**2)/(2*m)

w_test = np.array([0.1, -2.0, 3.0, -0.5])
b_test = 1.0

cost = compute_cost(X_train, y_train,w_test,b_test)
expected = np.mean((X_train @ w_test + b_test - y_train) ** 2) / 2

# print("cost:", cost)
# print("expected:", expected)

def compute_gradient(X, y, w, b):
    m = X.shape[0]
    err = X @ w + b - y
    dj_dw= X.T @ err /m
    dj_db = np.sum(err)/m
    return dj_dw, dj_db

# print(compute_gradient(X_train, y_train,w_test,b_test))
# check_gradient(compute_gradient)

def gradient_descent(X, y, w_init, b_init, alpha, iters):
    w, b = w_init.copy(), b_init
    J_hist = []
    for _ in range(iters):
        dj_dw, dj_db = compute_gradient(X, y, w, b)
        J_hist.append(compute_cost(X, y, w, b))
        w = w - alpha * dj_dw
        b = b - alpha * dj_db
    return w, b, J_hist

# check_gd(gradient_descent)

# alphas = [1e-8, 1e-7, 5e-7, 9e-7, 1e-6, 2e-6]
# _, _, hist = run_gradient_descent(X_train, y_train, 10, alpha =9e-7)
# plot_cost_i_w(X_train, y_train, hist)
    
# plot_cost_i_w(X_train, y_train, hist)

def zscore_normalize_features(X):
    mu= np.mean(X, axis=0)
    sigma = np.std(X, axis= 0)
    X_norm=(X- mu)/sigma

    return (X_norm, mu, sigma)

# check_zscore(zscore_normalize_features)

def minmax_normalize(X):
    X_min = np.min(X_train, axis=0)
    X_max = np.max(X_train, axis=0)
    X_scaled = (X - X_min)/(X_max- X_min)
    return (X_scaled, X_min, X_max)
# check_minmax(minmax_normalize)

def mean_normalize(X):
    mu= np.mean(X, axis=0)
    X_min = np.min(X_train, axis=0)
    X_max = np.max(X_train, axis=0)
    X_m= (X- mu)/(X_max-X_min)
    return (X_m, X_min, X_max)
# check_mean_norm(mean_normalize)

# def predict(x_new, w, b, mu, sigma):
#     x_norm = (x_new - mu) / sigma   
#     return np.dot(x_norm, w) + b

X_norm, X_mu, X_sigma = zscore_normalize_features(X_train)
w_norm, b_norm, _ = run_gradient_descent(X_norm, y_train, 1000, 0.1, verbose=False)
x_house = np.array([1200., 3., 1., 40.])
x_house_norm = (x_house - X_mu) / X_sigma
print(x_house_norm)
x_house_predict = np.dot(x_house_norm, w_norm) + b_norm
print(f" predicted price of a house with 1200 sqft, 3 bedrooms, 1 floor, 40 years old = ${x_house_predict*1000:0.0f}")
# check_predict(predict)