# Importing the libraries
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import BernoulliNB
import joblib

# Importing the dataset
dataset = pd.read_csv('diabetes.csv')

# Splitting the features and the dependent variable
X = dataset.drop('Outcome', axis=1).values
y = dataset.iloc[:, -1].values

# Splitting the dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

# Creating the pipeline 
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('classifier', RandomForestClassifier(random_state=0))
])

# Parameters grid to tune the classifier 
params = [
    {
        'classifier': [RandomForestClassifier()],
        'classifier__n_estimators': [50, 100],
        'classifier__max_depth': [None, 10, 20]
    },
    {
        'classifier': [SVC()],
        'classifier__C': [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1],
        'classifier__kernel': ['rbf'],
        'classifier__gamma': [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    },
    {
        'classifier': [SVC()],
        'classifier__C': [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1],
        'classifier__kernel': ['linear']
    },
    {
        'classifier': [XGBClassifier(eval_metric='logloss')]
    },
    {
        'classifier': [KNeighborsClassifier()],
        'classifier__n_neighbors': [5, 10, 15, 100],
        'classifier__weights': ['uniform', 'distance']
    },
    {
        'classifier': [BernoulliNB()],
        'classifier__fit_prior': [True, False],
        'classifier__alpha': [1.0, 0.5, 2.0]  
    }
]

# GridSearchCV with 10-fold CV to find best hyperparameters
grid = GridSearchCV(pipeline, param_grid=params, cv=10, scoring='accuracy', n_jobs=-1)

# Training the GridSearchCV
print("Training models with GridSearchCV...")
grid.fit(X_train, y_train)

print("Best model:", grid.best_estimator_)
print("Best hyperparameters:", grid.best_params_)
print("Best accuracy score:", grid.best_score_)

# Saving the best model
joblib.dump(grid.best_estimator_, "best_model.pkl")

# Predicting on test set using the best model
best_model = joblib.load("best_model.pkl")
y_pred = best_model.predict(X_test)

# Evaluation metrics on test set
print("\nTest Set Results:")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))