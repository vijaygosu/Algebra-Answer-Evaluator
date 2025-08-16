import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score, KFold, GridSearchCV
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import make_scorer, accuracy_score, precision_score, recall_score, f1_score, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

# Load the dataset from the provided Excel file
file_path = 'training_mathbert 2.xlsx'
data = pd.read_excel(file_path)

# Splitting the data into features and target
X = data.iloc[:, :-1]  # all feature columns
y = data.iloc[:, -1]   # the target column

# Categorizing the 'output' into three classes for classification purposes
y_class = y.apply(lambda x: 0 if x <= 1.5 else (1 if x <= 4.5 else 2))

# Creating models
lin_reg = LinearRegression()
# Including data scaling in the Logistic Regression model
log_reg = make_pipeline(StandardScaler(), LogisticRegression(solver='saga', max_iter=10000))

# Define the cross-validator for regression and classification
cv_reg = KFold(n_splits=10, shuffle=True, random_state=42)
cv_class = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

# Define the parameter grid for Logistic Regression
param_grid = [
    {'logisticregression__C': np.logspace(-4, 4, 20), 'logisticregression__penalty': ['l1'], 'logisticregression__solver': ['saga']},
    {'logisticregression__C': np.logspace(-4, 4, 20), 'logisticregression__penalty': ['l2'], 'logisticregression__solver': ['saga']},
    {'logisticregression__C': np.logspace(-4, 4, 20), 'logisticregression__penalty': ['elasticnet'], 'logisticregression__solver': ['saga'], 'logisticregression__l1_ratio': np.linspace(0, 1, 5)},
    {'logisticregression__C': np.logspace(-4, 4, 20), 'logisticregression__penalty': ['none'], 'logisticregression__solver': ['saga']}
]

# Set up the GridSearchCV for Logistic Regression
grid_search = GridSearchCV(log_reg, param_grid, cv=cv_class, scoring='accuracy', verbose=1, n_jobs=-1)

# Perform the grid search
grid_search.fit(X, y_class)

# Best parameters and best score
print("Best parameters for Logistic Regression:", grid_search.best_params_)
print("Best cross-validation score (accuracy): {:.4f}".format(grid_search.best_score_))

# Display Regression results (as before, no tuning for Linear Regression)
print("\nRegression Metrics:")
scores = cross_val_score(lin_reg, X, y, cv=cv_reg, scoring='r2')
print(f"Mean R2: {np.mean(scores):.4f}, Standard Deviation: {np.std(scores):.4f}")

# Optionally, you can evaluate the tuned Logistic Regression model using custom metrics
best_log_reg = grid_search.best_estimator_
cv_results_classification = {}
scoring_metrics_classification = {
    'accuracy': make_scorer(accuracy_score),
    'precision': make_scorer(precision_score, average='weighted'),
    'recall': make_scorer(recall_score, average='weighted'),
    'f1': make_scorer(f1_score, average='weighted')
}
for metric, scorer in scoring_metrics_classification.items():
    scores = cross_val_score(best_log_reg, X, y_class, cv=cv_class, scoring=scorer, n_jobs=-1)
    cv_results_classification[metric] = {
        'mean': np.mean(scores),
        'std': np.std(scores)
    }

print("\nTuned Classification Metrics:")
for metric, results in cv_results_classification.items():
    print(f"Mean {metric.upper()}: {results['mean']:.4f}, Standard Deviation: {results['std']:.4f}")
