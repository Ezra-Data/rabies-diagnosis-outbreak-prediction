# Random_Forest.py
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from Decision_Tree import Decision_Tree


class Forest_Base(BaseEstimator):
    # many trees, each on a random sample of the rows, then average the answers

    def __init__(self, n_estimators=100, max_depth=5, min_samples_leaf=5, max_features=None, seed=42):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.seed = seed

    def fit(self, X, Y):
        X = np.asarray(X, dtype=float)
        Y = np.asarray(Y, dtype=float)
        self.classes_ = np.array([0, 1])
        rng = np.random.RandomState(self.seed)
        n, n_features = X.shape
        max_features = self.max_features
        if max_features is None:
            max_features = max(1, int(np.sqrt(n_features)))
        self.trees = []
        for i in range(self.n_estimators):
            rows = rng.randint(0, n, n)            # random sample with repeats
            tree = Decision_Tree(self.max_depth, self.min_samples_leaf, max_features, self.seed + i)
            tree.fit(X[rows], Y[rows])
            self.trees.append(tree)
        return self

    def predict_value(self, X):
        return np.mean([tree.predict_value(X) for tree in self.trees], axis=0)


class Random_Forest(ClassifierMixin, Forest_Base):
    def predict_proba(self, X):
        p = self.predict_value(X)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return np.where(self.predict_value(X) >= 0.5, 1, 0)


class Random_Forest_Regressor(RegressorMixin, Forest_Base):
    # same forest, but predict gives the number (used for outbreak counts)
    def predict(self, X):
        return self.predict_value(X)