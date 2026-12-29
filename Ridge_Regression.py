# Ridge_Regression.py
import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin


class Scaler():
    # puts every column on the same scale: (value - mean) / standard deviation
    def fit(self, X):
        self.mean = X.mean(axis=0)
        self.std = X.std(axis=0)
        self.std[self.std == 0] = 1
        return self

    def transform(self, X):
        return (X - self.mean) / self.std


class Ridge_Regression(RegressorMixin, BaseEstimator):

    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, X, Y):
        X = np.asarray(X, dtype=float)
        Y = np.asarray(Y, dtype=float)
        self.scaler = Scaler().fit(X)
        X = self.scaler.transform(X)
        self.b = Y.mean()
        n = X.shape[1]
        # closed form: w = (X'X + alpha*I)^-1 X'y
        self.w = np.linalg.solve(X.T.dot(X) + self.alpha * np.eye(n), X.T.dot(Y - self.b))
        return self

    def predict(self, X):
        X = self.scaler.transform(np.asarray(X, dtype=float))
        return np.maximum(X.dot(self.w) + self.b, 0)      # a count cannot be negative