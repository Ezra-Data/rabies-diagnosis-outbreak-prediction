# Gradient_Boosting.py
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from Decision_Tree import Decision_Tree


def sigmoid(z):
    z = np.clip(z, -30, 30)          # stops overflow
    return 1 / (1 + np.exp(-z))


class Gradient_Boosting(ClassifierMixin, BaseEstimator):
    # small trees added one by one, each one fixing the errors left by the last

    def __init__(self, n_estimators=100, learning_rate=0.1, max_depth=3, min_samples_leaf=5, seed=42):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.seed = seed

    def fit(self, X, Y):
        X = np.asarray(X, dtype=float)
        Y = np.asarray(Y, dtype=float)
        self.classes_ = np.array([0, 1])
        p = np.clip(Y.mean(), 1e-6, 1 - 1e-6)
        self.start = np.log(p / (1 - p))           # starting score
        score = np.full(len(Y), self.start)
        self.trees = []
        for i in range(self.n_estimators):
            error = Y - sigmoid(score)              # what is still wrong
            tree = Decision_Tree(self.max_depth, self.min_samples_leaf, None, self.seed + i)
            tree.fit(X, error)
            score = score + self.learning_rate * tree.predict_value(X)
            self.trees.append(tree)
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        score = np.full(len(X), self.start)
        for tree in self.trees:
            score = score + self.learning_rate * tree.predict_value(X)
        p = sigmoid(score)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return np.where(self.predict_proba(X)[:, 1] >= 0.5, 1, 0)