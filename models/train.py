from sklearn.svm import SVC
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, VotingClassifier
from sklearn.neighbors import KNeighborsClassifier
try:
    from xgboost import XGBClassifier
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False
except Exception:
    # Catching other loading errors like the libomp one
    XGB_AVAILABLE = False

def get_models():
    """
    Returns a dictionary of models as per the guide priority order.
    """
    models = {
        "SVM (RBF)": SVC(kernel='rbf', C=10, probability=True, random_state=42),
        "Extreme Random Trees": ExtraTreesClassifier(n_estimators=100, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "KNN": KNeighborsClassifier(n_neighbors=5)
    }
    
    if XGB_AVAILABLE:
        models["XGBoost"] = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
    else:
        print("XGBoost skipped (not available or libomp missing)")
        
    return models

def train_all_models(models, X_train, y_train):
    trained_models = {}
    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        trained_models[name] = model
    return trained_models

def get_voting_classifier(models):
    """
    Creates a voting classifier from the best individual models.
    """
    # Filter out KNN and XGBoost (if missing)
    estimators = []
    if "SVM (RBF)" in models:
        estimators.append(('svm', models["SVM (RBF)"]))
    if "Extreme Random Trees" in models:
        estimators.append(('et', models["Extreme Random Trees"]))
    if "Random Forest" in models:
        estimators.append(('rf', models["Random Forest"]))
        
    voting_clf = VotingClassifier(estimators=estimators, voting='soft')
    return voting_clf
