"""
train.py - Train the two models used by UPI Fraud Radar:

  * DecisionTreeClassifier   (fast, explainable)
  * RandomForestClassifier   (200 trees, more accurate)

Both are trained on the SMOTE-balanced training sample.
"""
import logging
import time

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

from config import DECISION_TREE_PKL, RANDOM_FOREST_PKL, RANDOM_STATE

logger = logging.getLogger(__name__)


def train_decision_tree(X, y):
    logger.info("Training DecisionTreeClassifier ...")
    t0 = time.time()
    model = DecisionTreeClassifier(max_depth=12, class_weight="balanced", random_state=RANDOM_STATE)
    model.fit(X, y)
    joblib.dump(model, DECISION_TREE_PKL)
    logger.info("  done in %.1f s -> %s", time.time() - t0, DECISION_TREE_PKL)
    return model


def train_random_forest(X, y):
    logger.info("Training RandomForestClassifier (200 trees) ...")
    t0 = time.time()
    model = RandomForestClassifier(n_estimators=200, max_depth=12, class_weight="balanced",
                                   random_state=RANDOM_STATE, n_jobs=-1)
    model.fit(X, y)
    joblib.dump(model, RANDOM_FOREST_PKL)
    logger.info("  done in %.1f s -> %s", time.time() - t0, RANDOM_FOREST_PKL)
    return model


def train_all(data: dict) -> dict:
    X, y = data["X_train_smote"], data["y_train_smote"]
    return {
        "DecisionTree": train_decision_tree(X, y),
        "RandomForest": train_random_forest(X, y),
    }
