# Decision_Tree.py
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


class Decision_Tree(ClassifierMixin, BaseEstimator):
    # for 0/1 targets, gini and variance choose the same splits,
    # so each leaf stores the average of the target (the share of 1s)

    def __init__(self, max_depth=5, min_samples_leaf=5, max_features=None, seed=42):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features      # used by the random forest
        self.seed = seed

    def fit(self, X, Y):
        X = np.asarray(X, dtype=float)
        Y = np.asarray(Y, dtype=float)
        self.classes_ = np.array([0, 1])
        self.rng = np.random.RandomState(self.seed)
        self.tree = self.build(X, Y, 0)
        return self

    def build(self, X, Y, depth):
        leaf = {"value": Y.mean()}
        # stop when deep enough, too few rows, or all targets are equal
        if depth >= self.max_depth or len(Y) < 2 * self.min_samples_leaf or Y.min() == Y.max():
            return leaf
        feature, threshold = self.best_split(X, Y)
        if feature is None:
            return leaf
        left = X[:, feature] <= threshold
        return {"feature": feature, "threshold": threshold, "value": Y.mean(),
                "left": self.build(X[left], Y[left], depth + 1),
                "right": self.build(X[~left], Y[~left], depth + 1)}

    def best_split(self, X, Y):
        n, n_features = X.shape
        features = np.arange(n_features)
        if self.max_features is not None:
            features = self.rng.choice(n_features, min(self.max_features, n_features), replace=False)
        total = Y.sum()
        parent_score = total ** 2 / n
        best_gain, best_feature, best_threshold = 1e-12, None, None
        for f in features:
            order = np.argsort(X[:, f], kind="stable")
            xs = X[order, f]
            ys = Y[order]
            left_n = np.arange(1, n)
            right_n = n - left_n
            left_sum = np.cumsum(ys)[:-1]
            right_sum = total - left_sum
            # bigger score = purer left and right groups
            score = left_sum ** 2 / left_n + right_sum ** 2 / right_n
            allowed = (xs[:-1] != xs[1:]) & (left_n >= self.min_samples_leaf) & (right_n >= self.min_samples_leaf)
            if not allowed.any():
                continue
            score = np.where(allowed, score, -np.inf)
            i = score.argmax()
            gain = score[i] - parent_score
            if gain > best_gain:
                best_gain, best_feature, best_threshold = gain, f, (xs[i] + xs[i + 1]) / 2
        return best_feature, best_threshold

    def fill(self, X, rows, node, out):
        if "feature" not in node:
            out[rows] = node["value"]
            return
        goes_left = X[rows, node["feature"]] <= node["threshold"]
        self.fill(X, rows[goes_left], node["left"], out)
        self.fill(X, rows[~goes_left], node["right"], out)

    def predict_value(self, X):
        X = np.asarray(X, dtype=float)
        out = np.zeros(len(X))
        self.fill(X, np.arange(len(X)), self.tree, out)
        return out

    def predict_proba(self, X):
        p = self.predict_value(X)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return np.where(self.predict_value(X) >= 0.5, 1, 0)