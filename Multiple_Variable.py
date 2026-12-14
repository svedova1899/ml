import copy, math
import numpy as np
import matplotlib.pyplot as plt

X_train = np.array([[2104, 5, 1, 45], [1416, 3, 2, 40], [852, 2, 1, 35]])
y_train = np.array([460, 232, 178])
print(X_train, y_train)
b_init = 785.1811367994083
w_init = np.array([ 0.39133535, 18.75376741, -53.36032453, -26.42131618])
print(f"w_init shape: {w_init.shape}, b_init type: {type(b_init)}")

# def predict_single_loop(x, w, b):
#     n = x.shape[0]
#     p = 0
#     for i in range(n):
#         p_i = x[i]*w[i]
#         p= p+p_i
#     p=p+b
#     return p

# x_vec = X_train[0,:]
# print(f"x_vec shape {x_vec.shape}, x_vec value: {x_vec}")
# f_wb = predict_single_loop(x_vec, w_init, b_init)
# print(f"f_wb shape {f_wb.shape}, prediction: {f_wb}")

# def predict(x, w, b):
#     p = np.dot(x, w)+b
#     return p

# # x_vec = X_train[0,:]
# # print(f"x_vec shape {x_vec.shape}, x_vec value: {x_vec}")
# # f_wb = predict_single_loop(x_vec, w_init, b_init)
# # print(f"f_wb shape {f_wb.shape}, prediction: {f_wb}")

# def cost(X, y, w, b):
#     m = X.shape[0]
#     cost = 0.0
#     for i in range(m):
#         f_wb_i= np.dot(X[i], w)+b
#         cost = cost+ (f_wb_i - y[i])**2
#     cost= cost/ (2*m)
#     return cost

# initial_cost = cost(X_train, y_train, w_init, b_init)
# # print(f'Cost at optimal w : {cost}')

# def compute_gradient(X, y, w, b):
#     m,n = X.shape
#     dj_dw = np.zeros((n,))
#     dj_db = 0.

#     for i in range(m):                             
#         err = (np.dot(X[i], w) + b) - y[i]   
#         for j in range(n):                         
#             dj_dw[j] = dj_dw[j] + err * X[i, j]    
#         dj_db = dj_db + err                        
#     dj_dw = dj_dw / m                                
#     dj_db = dj_db / m 
#     return dj_db, dj_dw       

# tmp_dj_db, tmp_dj_dw = compute_gradient(X_train, y_train, w_init, b_init)
# # print(f'dj_db at initial w,b: {tmp_dj_db}')
# # print(f'dj_dw at initial w,b: \n {tmp_dj_dw}')

# def gradient_descent(X, y, w_in, b_in, cost_function, gradient_function, alpha, num_iters):
#     J_history = []
#     w= copy.deepcopy(w_in)
#     b=b_in

#     for i in range(num_iters):
#         dj_db, dj_dw= gradient_function(X, y, w, b)
#         w = w - alpha *dj_dw
#         b = b- alpha * dj_db
#         if i<100000:
#             J_history.append(cost_function(X, y, w, b))
#         if i% math.ceil(num_iters/10)==0:
#             print(f"Iteration {i:4d}: Cost {J_history[-1]:8.2f}   ")
#     return w, b, J_history

# initial_w = np.zeros_like(w_init)
# initial_b = 0.
# # some gradient descent settings
# iterations = 1000
# alpha = 5.0e-7
# # run gradient descent 
# w_final, b_final, J_hist = gradient_descent(X_train, y_train, initial_w, initial_b,
#                                                     cost, compute_gradient, 
#                                                     alpha, iterations)
# print(f"b,w found by gradient descent: {b_final:0.2f},{w_final} ")
# m,_ = X_train.shape
# for i in range(m):
#     print(f"prediction: {np.dot(X_train[i], w_final) + b_final:0.2f}, target value: {y_train[i]}")


# fig, (ax1, ax2) = plt.subplots(1, 2, constrained_layout=True, figsize=(12, 4))
# ax1.plot(J_hist)
# ax2.plot(100 + np.arange(len(J_hist[100:])), J_hist[100:])
# ax1.set_title("Cost vs. iteration");  ax2.set_title("Cost vs. iteration (tail)")
# ax1.set_ylabel('Cost')             ;  ax2.set_ylabel('Cost') 
# ax1.set_xlabel('iteration step')   ;  ax2.set_xlabel('iteration step') 
# plt.show()

x_house = np.array([1200, 3, 1, 40])
def predict_new_house(x, w, b):
    n= x.shape[0]
    p=0
    # f_wb= np.dot(x_house, w_init)+b_init
    for i in range(n):
        p_i= x[i]*w[i]
        p= p_i +p
    p=p+b
    return p
price= predict_new_house(x_house, w_init, b_init)
# print(price)

def cost_fun(x, y,w,b):
    m = x.shape[0]
    y_hat = np.dot(x, w) + b
    return np.sum((y_hat - y)**2)/(2*m)
#     cost = 0.0
#     for i in range(m):
#         f_wb_i = np.dot(X[i], w)+b
#         cost = cost + ( f_wb_i - y[i])**2
#     cost = cost/(2*m)
#     return cost

n = X_train.shape[1]  
w_zero = np.zeros(n) 
b_zero = 0.0 



cost = cost_fun(X_train, y_train, w_zero, b_zero)
print(cost)

# def gradient(X, w,b, y):
#     m,n = X.shape         
#     dj_dw = np.zeros((n,))
#     dj_db = 0.
#     for i in range(m):
#         f_wb_i = np.dot(X[i], w) + b
#         err = f_wb_i - y[i]
#         for j in range(n):
#             dj_dw[j] = err * X[i, j]+dj_dw[j]
#         dj_db = dj_db + err
#     dj_dw = dj_dw / m                                
#     dj_db = dj_db / m
#     return dj_db, dj_dw

# tmp_dj_db, tmp_dj_dw = gradient(X_train, w_zero,b_zero, y_train)
# print(tmp_dj_db)
# print(tmp_dj_dw)