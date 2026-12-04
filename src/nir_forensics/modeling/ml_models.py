#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Oct 21 14:56:33 2026

@author: kathrin
"""


from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.model_selection import RandomizedSearchCV
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

import pandas as pd


def fit_dummy_classifier(train_features: pd.DataFrame,
                         train_target: pd.Series):
    """Fits a DummyClassifier using the provided training data.

    Args:
        train_features (pd.DataFrame): Training features.
        train_target (pd.Series): Training target labels.

    Returns:
        DummyClassifier: Fitted dummy classifier.
    """
    dummy_clf = DummyClassifier(strategy="prior", random_state=42)
    dummy_clf.fit(train_features, train_target)

    return dummy_clf

def fit_random_forest_classifier(train_features: pd.DataFrame,
                         train_target: pd.Series,
                         n_estimators = 100, random_state = 42, class_weight = None):
    """Fits a RandomForestClassifier using the provided training data.

    Args:
        train_features (pd.DataFrame): Training features.
        train_target (pd.Series): Training target labels.

    Returns:
        RandomForestClassifier: Fitted random forest classifier.
    """
    rfc_clf = RandomForestClassifier(n_estimators = n_estimators, random_state = random_state, class_weight = class_weight)
    rfc_clf.fit(train_features, train_target)

    return rfc_clf

def fit_svm_classifier(train_features: pd.DataFrame,
                         train_target: pd.Series,
                         C=1.0, 
                         kernel="rbf",
                         gamma="scale"
                         ):
    """Fits a Support Vector Machine (SVM) using the provided training data.

        Args:
            train_features (pd.DataFrame): Training features.
            train_target (pd.Series): Training target labels.
            C (float): Regularization parameter.
            kernel (str): Kernel type.
            gamma (str or float): Kernel coefficient.
        
        Returns:
            Pipeline: Fitted SVM pipeline including StandardScaler and SVC.
        """
    svm_clf = make_pipeline(StandardScaler(), SVC(C=C, kernel=kernel, gamma=gamma))
    svm_clf.fit(train_features, train_target)
    return svm_clf

def fit_extra_trees_classifier(train_features: pd.DataFrame,
                         train_target: pd.Series,
                         n_estimators = 100, random_state = 42, class_weight = None):
    """Fits an ExtraTreesClassifier using the provided training data.

    Args:
        train_features (pd.DataFrame): Training features.
        train_target (pd.Series): Training target labels.

    Returns:
        ExtraTreesClassifier: Fitted Extra Trees classifier.
    """
    et_clf = ExtraTreesClassifier(n_estimators = n_estimators, random_state = random_state, class_weight = class_weight)
    et_clf.fit(train_features, train_target)

    return et_clf

def optimize_extra_trees(
                        train_features: pd.DataFrame,
                        train_target: pd.Series,
                        cv,
                        param_distributions=None,
                        n_iter=30,
                        scoring="f1_macro",
                        random_state=42,
                        n_jobs=-1
                    ):
    
    if param_distributions is None:
        param_distributions = {
                         "criterion": ["gini", "entropy", "log_loss"],
                         "n_estimators": [200, 400, 600, 800],
                         "max_features": ["sqrt", "log2", 0.3, 0.5, 0.7, 1.0],
                         "bootstrap": [True, False],
                         "class_weight": [None, "balanced"],
                         "max_depth": [None, 10, 20, 30, 50],
                         "min_samples_split": [2, 5, 10, 20],
                         "min_samples_leaf": [1, 2, 4, 8]
                     }
    estimator = ExtraTreesClassifier(random_state=random_state)
    et_opt = RandomizedSearchCV(estimator, 
                             param_distributions, 
                             cv=cv, 
                             n_iter=n_iter, 
                             scoring=scoring, 
                             n_jobs=n_jobs, 
                             random_state=random_state,
                             refit=True,
                             error_score="raise")
    et_opt.fit(train_features, train_target)
    return et_opt
    
    
    
