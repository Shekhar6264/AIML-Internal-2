import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, precision_score, recall_score

df = pd.read_csv('loan_data.csv')
X = df.iloc[:, :-1]
y = df.iloc[:, -1]

X = pd.get_dummies(X,drop_first=True)
if y.dtype == object:
    y = pd.get_dummies(y,drop_first=True)

X = X.fillna(X.mode().iloc[0])

X = StandardScaler().fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LogisticRegression(max_iter=1000)
model.fit(X_train,y_train)
y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred, average='weighted'))
print("Recall:", recall_score(y_test, y_pred, average='weighted'))

# Naive Bayes
nb_model = GaussianNB()
nb_model.fit(X_train, y_train)
nb_pred = nb_model.predict(X_test)

print("Naive Bayes Accuracy:", accuracy_score(y_test, nb_pred))
print("Naive Bayes Precision:", precision_score(y_test, nb_pred, average='weighted'))
print("Naive Bayes Recall:", recall_score(y_test, nb_pred, average='weighted'))
