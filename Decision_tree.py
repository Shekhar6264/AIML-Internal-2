from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, BaggingClassifier, AdaBoostClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Data
X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3)

# Models
models = {
    "DT": DecisionTreeClassifier(max_depth=3),
    "RF": RandomForestClassifier(n_estimators=50),
    "Bag": BaggingClassifier(estimator=DecisionTreeClassifier(max_depth=3)),
    "Boost": AdaBoostClassifier(),
    "SVC": SVC(probability=True),   # 🔥 added
    "Stack": StackingClassifier(
        estimators=[
            ('dt', DecisionTreeClassifier(max_depth=3)),
            ('svc', SVC(probability=True))
        ],
        final_estimator=LogisticRegression()
    )
}

# Train + Evaluate
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    print(name,
          accuracy_score(y_test, y_pred),
          precision_score(y_test, y_pred, average='macro'),
          recall_score(y_test, y_pred, average='macro'),
          f1_score(y_test, y_pred, average='macro'))