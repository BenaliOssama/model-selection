import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split, cross_validate
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

housing = fetch_california_housing()
X, y = housing['data'], housing['target']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, shuffle=True, random_state=43)

pipe = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler()),
    ('lr', LinearRegression())
])

cv_results = cross_validate(pipe, X_train, y_train, cv=10, scoring='r2')

print("Scores on validation sets:\n", cv_results['test_score'])
print("\nMean of scores on validation sets:\n", cv_results['test_score'].mean())
print("\nStandard deviation of scores on validation sets:\n", cv_results['test_score'].std())
