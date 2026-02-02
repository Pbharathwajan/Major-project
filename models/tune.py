from sklearn.model_selection import GridSearchCV
from sklearn.svm import SVC
from sklearn.ensemble import ExtraTreesClassifier

def tune_svm(X_train, y_train):
    print("Tuning SVM...")
    param_grid = {
        'C': [0.1, 1, 10], 
        'gamma': ['scale', 'auto', 0.1, 0.01],
        'kernel': ['rbf']
    }
    grid = GridSearchCV(SVC(probability=True, random_state=42), param_grid, cv=3, verbose=2, n_jobs=-1)
    grid.fit(X_train, y_train)
    print(f"Best SVM Params: {grid.best_params_}")
    print(f"Best SVM Score: {grid.best_score_:.4f}")
    return grid.best_estimator_

def tune_et(X_train, y_train):
    print("Tuning Extreme Random Trees...")
    param_grid = {
        'n_estimators': [100, 200],
        'min_samples_split': [2, 5],
        'min_samples_leaf': [1, 2]
    }
    grid = GridSearchCV(ExtraTreesClassifier(random_state=42), param_grid, cv=3, verbose=2, n_jobs=-1)
    grid.fit(X_train, y_train)
    print(f"Best ET Params: {grid.best_params_}")
    print(f"Best ET Score: {grid.best_score_:.4f}")
    return grid.best_estimator_
