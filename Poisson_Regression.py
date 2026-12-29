# Poisson_Regression.py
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


class Poisson_Regression(RegressorMixin, BaseEstimator):

    def __init__(self, learning_rate=0.05, no_of_iterations=2000, l2=0.0):
        self.learning_rate = learning_rate
        self.no_of_iterations = no_of_iterations
        self.l2 = l2

    def fit(self, X, Y):
        X = np.asarray(X, dtype=float)
        Y = np.asarray(Y, dtype=float)
        self.scaler = Scaler().fit(X)
        X = self.scaler.transform(X)
        m, n = X.shape
        self.w = np.zeros(n)
        self.b = np.log(max(Y.mean(), 1e-6))        # start at the average count
        for i in range(self.no_of_iterations):
            mu = np.exp(np.clip(X.dot(self.w) + self.b, -20, 8))     # predicted count
            dw = (1 / m) * np.dot(X.T, (mu - Y)) + self.l2 * self.w
            db = (1 / m) * np.sum(mu - Y)
            self.w = self.w - self.learning_rate * dw
            self.b = self.b - self.learning_rate * db
        return self

    def predict(self, X):
        X = self.scaler.transform(np.asarray(X, dtype=float))
        return np.exp(np.clip(X.dot(self.w) + self.b, -20, 8))