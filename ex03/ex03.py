import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestRegressor

housing = fetch_california_housing()
X, y = housing['data'], housing['target']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, shuffle=True, random_state=43)

# Question 1: Grid Search
parameters = {
    'n_estimators': [10, 50, 75],
    'max_depth': [4, 7, 10]
}

rf = RandomForestRegressor()
gridsearch = GridSearchCV(rf,
                          parameters,
                          cv=5,
                          n_jobs=-1,
                          scoring='neg_mean_squared_error')
gridsearch.fit(X_train, y_train)

# Question 2: best results
print("Best score:", gridsearch.best_score_)
print("Best params:", gridsearch.best_params_)
print("CV results:", gridsearch.cv_results_)

# Question 3: score on test set
print("Score on test set:", gridsearch.score(X_test, y_test))
