import numpy as np    
import time

a = np.zeros(4)
print(f"np.zeros(4): a= {a}, a.shape = {a.shape}")
a = np.arange(4)
print(f"np.arange(4): a= {a}, a.shape = {a.shape}")
a = np.random.rand(4)
print(f"np.random.rand(4): a= {a}, a.shape = {a.shape}")
a = np.array([1,2,3,4])
print(f"np.array([1,2,3,4]): a= {a}, a.shape = {a.shape}")
#indexing
print(f"a[2].shape: a= {a[2].shape}, a[2]={a[2]}")
print(f"a[-1] = {a[-1]}")
#slicing
a = np.arange(10)
c = a[2:7:1]; print("a[2:7:1]=", c)
c = a[2:7:2]; print("a[2:7:2]=", c)
c = a[3:]; print("a[3:]=", c)
c = a[:3]; print("a[:3]=", c)
c = a[:]; print("a[:]=", c)
#Single vector operations
b = -a
print(f"b = -a        : {b}")
b = np.sum(a)
print(f"b = np.sum(a) : {b}")
b = np.mean(a)
print(f"b = np.mean(a): {b}")
b = a**2
print(f"b = a**2      : {b}")
#Vector Vector element-wise operations
a = np.array([ 1, 2, 3, 4])
b = np.array([-1,-2, 3, 4])
print(a+b)
#Of course, for this to work correctly, the vectors must be of the same size:
c = np.array([1, 2])
try:
    d = a + c
except Exception as e:
    print("The error message you'll see is:")
    print(e)
#Scalar Vector operations
a = np.array([1, 2, 3, 4])
b = 5 * a 
print(f"b = 5 * a : {b}")
#Vector Vector dot product
a = np.array([1, 2, 3, 4])
b = np.array([-1, 4, 3, 2])
c = np.dot(a, b)
print("fNumPy 1-D np.dot(a, b) = {c}, np.dot(a, b).shape = {c.shape}")
#The Need for Speed: vector vs for loop
np.random.default_rng(seed=1)
a = np.random.rand(10000000)
b = np.random.rand(10000000)

tic = time.time() 
c = np.dot(a, b)
toc = time.time()
print(f"np.dot(a, b) =  {c:.4f}")
print(f"Vectorized version duration: {1000*(toc-tic):.4f} ms ")

X = np.array([[1],[2],[3],[4]])
w = np.array([2])
c = np.dot(X[1], w)

print(f"X[1] has shape {X[1].shape}")
print(f"w has shape {w.shape}")
print(f"c has shape {c.shape}")


#Matrices
a = np.zeros((1,5))#1 column and 5 rows
print(f"a shape = {a.shape}, a = {a}") 
a = np.zeros((2,5))#1 column and 5 rows
print(f"a shape = {a.shape}, a = {a}") 

a = np.array([[5], [4], [3]]); print(f" a shape = {a.shape}, np.array: a = {a}")          
#Indexing Matrices
a = np.arange(6).reshape(-1, 2)#-1 в .reshape(-1, 2) — это «кнопка автоподбора» для размера этого измерения. Ты говоришь NumPy: «Я точно знаю, что в каждой строке должно быть 2 элемента, а сколько всего получится строк — посчитай сам».
print(f"a.shape: {a.shape}, \na= {a}")
print(f"\na[2,0].shape:   {a[2, 0].shape}, a[2,0] = {a[2, 0]}")
#Slicing
a = np.arange(20).reshape(-1, 10)
print(f"a = \n{a}")
print("a[0, 2:7:1] = ", a[0, 2:7:1], ",  a[0, 2:7:1].shape =", a[0, 2:7:1].shape, "a 1-D array")

print("a[:, 2:7:1] = \n", a[:, 2:7:1], ",  a[:, 2:7:1].shape =", a[:, 2:7:1].shape, "a 2-D array")

print("a[:,:] = \n", a[:,:], ",  a[:,:].shape =", a[:,:].shape)

print("a[1,:] = ", a[1,:], ",  a[1,:].shape =", a[1,:].shape, "a 1-D array")

print("a[1]   = ", a[1],   ",  a[1].shape   =", a[1].shape, "a 1-D array")
