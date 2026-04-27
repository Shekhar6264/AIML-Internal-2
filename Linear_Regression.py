import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.metrics import mean_squared_error, r2_score

# Load dataset
df = pd.read_csv('Salary_dataset.csv')
X = df.iloc[:, :-1]
y = df.iloc[:, -1]

# Preprocessing
X = StandardScaler().fit_transform(X.fillna(X.mean()))
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

results = []

# Linear, Ridge, Lasso
models = [
    ("Linear", LinearRegression()),
    ("Ridge", Ridge()),
    ("Lasso", Lasso())
]

for name, model in models:
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)
    results.append([name, rmse, r2])

# Polynomial Regression
poly = PolynomialFeatures(degree=2)
X_poly = poly.fit_transform(X)
X_train_poly, X_test_poly, y_train_poly, y_test_poly = train_test_split(X_poly, y, test_size=0.2)

model = LinearRegression()
model.fit(X_train_poly, y_train_poly)
predictions = model.predict(X_test_poly)
results.append(["Polynomial", np.sqrt(mean_squared_error(y_test_poly, predictions)), r2_score(y_test_poly, predictions)])

# Gradient Descent
Xg = np.c_[np.ones(len(X)), X]   # add bias
theta = np.zeros(Xg.shape[1])   # initialize

for _ in range(1000):
    theta -= 0.01 * Xg.T.dot(Xg.dot(theta) - y)

pred = Xg.dot(theta)
results.append(["GradientDescent", np.sqrt(mean_squared_error(y, pred)), r2_score(y, pred)])

# Output
print(pd.DataFrame(results, columns=["Model", "RMSE", "R2"]))