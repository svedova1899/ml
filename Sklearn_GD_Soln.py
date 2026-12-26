import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import SGDRegressor
from sklearn.preprocessing import StandardScaler
from utils.lab_utils_multi import *
np.set_printoptions(precision=2)

X_train, y_train = load_house_data()
X_features = ['size(sqft)','bedrooms','floors','age']
# print(X_train)

# Scale/normalize the training data
scaler = StandardScaler()
X_norm = scaler.fit_transform(X_train)
# print(f"Peak to Peak range by column in Raw        X:{np.ptp(X_train, axis=0)}")  
# print(f"Peak to Peak range by column in Normalized X:{np.ptp(X_norm,axis=0)}") 

# Create and fit the regression model
sgdr = SGDRegressor(max_iter=1000)
sgdr.fit(X_norm, y_train)
print(sgdr)
print(f"number of iterations completed: {sgdr.n_iter_}, number of weo=ight updates: {sgdr.t_}")
