import numpy as np
import matplotlib.pyplot as plt
import time

x_train = np.array([1.0, 1.5, 2.0, 2.5, 3.0])
y_train = np.array([300.0, 400.0, 500.0, 600.0, 700.0])
# m = x_train.shape[0]
# m2 = len(x_train)
# print(m, m2)

# for i in range(m):
#     x_i = x_train[i]
#     y_i = y_train[i]
#     print(f"(x^({i}), y^({i})) = ({x_i}, {y_i})")

# plt.scatter(x_train, y_train, marker='x', c='r')
# plt.title('Housing Prices')
# plt.ylabel('Price (in 1000s of dollarsylabel)')
# plt.xlabel('Size (1000 sqft)')
# plt.show()


# def compute_model_output(x, w, b):
#     m = x.shape[0]
#     f_wb = np.zeros(m)
#     for i in range(m):
#         f_wb[i] = w * x[i] + b
#     return f_wb
# print(compute_model_output(x_train, 200, 100))

# def compute_model_output_vec(x, w, b):
#     return w * x + b
# print(compute_model_output_vec(x_train, 200, 100))

# check = np.allclose(compute_model_output(x_train, 200, 100),
#                     compute_model_output_vec(x_train, 200, 100))
# print(check)

# big_x = np.arange(1_000_000)

# start = time.perf_counter()
# compute_model_output(big_x, 200, 100)
# end = time.perf_counter()
# print(f"Цикл: {end - start:.6f} сек.")

# start = time.perf_counter()
# compute_model_output_vec(big_x, 200, 100)
# end = time.perf_counter()
# print(f"Вектор: {end - start:.6f} сек.")

# tmp_f_wb= compute_model_output(x_train, 100, 100)
# tmp_f_wb2 = compute_model_output(x_train, 200, 100)

# plt.plot(x_train, tmp_f_wb, c='b',label='Our Prediction1')
# plt.plot(x_train, tmp_f_wb2, c='b',label='Our Prediction2')
# plt.scatter(x_train, y_train, marker='x', c='r',label='Actual Values')
# plt.title("Housing Prices")
# plt.ylabel('Price (in 1000s of dollars)')
# plt.xlabel('Size (1000 sqft)')
# plt.legend()
# plt.show()


# def fit_two_points(x, y):
#     w = (y[1] - y[0]) / (x[1] - x[0])
#     b = y[0]- w * x[0]
#     return w, b
# print(fit_two_points(x_train, y_train))

def predict_price(sqft, w, b):
    x_i = sqft / 1000
    cost = w * x_i + b
    print(f"${cost:.0f} thousand dollars")

predict_price(1200, 200, 100) 
predict_price(2500, 200, 100)

