import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.metrics import mean_squared_error, r2_score

# Load dataset
df = pd.read_csv('Salary_dataset.csv')   # change name in exam

X = df.iloc[:, :-1]
y = df.iloc[:, -1]
    
# Preprocessing
X = X.fillna(X.mean())
X = StandardScaler().fit_transform(X)

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

results = []

# 1. Least Squares (Linear Regression)
lr = LinearRegression()
lr.fit(X_train, y_train)
y_pred = lr.predict(X_test)
results.append(["Linear", np.sqrt(mean_squared_error(y_test,y_pred)), r2_score(y_test,y_pred)])

# 2. Ridge
ridge = Ridge(alpha=1.0)
ridge.fit(X_train, y_train)
y_pred = ridge.predict(X_test)
results.append(["Ridge", np.sqrt(mean_squared_error(y_test,y_pred)), r2_score(y_test,y_pred)])

# 3. LASSO
lasso = Lasso(alpha=0.01)
lasso.fit(X_train, y_train)
y_pred = lasso.predict(X_test)
results.append(["Lasso", np.sqrt(mean_squared_error(y_test,y_pred)), r2_score(y_test,y_pred)])

# 4. Polynomial Regression
poly = PolynomialFeatures(degree=2)
X_poly = poly.fit_transform(X)

X_train_p, X_test_p, y_train_p, y_test_p = train_test_split(X_poly, y, test_size=0.2)

model = LinearRegression()
model.fit(X_train_p, y_train_p)
y_pred = model.predict(X_test_p)
results.append(["Polynomial", np.sqrt(mean_squared_error(y_test_p,y_pred)), r2_score(y_test_p,y_pred)])

# 5. Gradient Descent (manual)
X_gd = np.c_[np.ones(X.shape[0]), X]
theta = np.zeros(X_gd.shape[1])

lr_rate = 0.01
n = 1000

for _ in range(n):
    gradients = 2/X_gd.shape[0] * X_gd.T.dot(X_gd.dot(theta) - y)
    theta -= lr_rate * gradients

y_pred = X_gd.dot(theta)
results.append(["GradientDescent", np.sqrt(mean_squared_error(y,y_pred)), r2_score(y,y_pred)])

# Table
result_df = pd.DataFrame(results, columns=["Model","RMSE","R2"])
print(result_df)