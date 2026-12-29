# Logistic_Regression.py
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


def sigmoid(z):
    z = np.clip(z, -30, 30)          # stops overflow
    return 1 / (1 + np.exp(-z))


class Scaler():
    # puts every column on the same scale: (value - mean) / standard deviation
    def fit(self, X):
        self.mean = X.mean(axis=0)
        self.std = X.std(axis=0)
        self.std[self.std == 0] = 1
        return self

    def transform(self, X):
        return (X - self.mean) / self.std


class Logistic_Regression(ClassifierMixin, BaseEstimator):

    # declaring learning rate and number of iterations (hyperparameters)
    def __init__(self, learning_rate=0.1, no_of_iterations=1000):
        self.learning_rate = learning_rate
        self.no_of_iterations = no_of_iterations

    # fit function to train the model
    def fit(self, X, Y):
        X = np.asarray(X, dtype=float)
        Y = np.asarray(Y)
        self.classes_ = np.array([0, 1])
        self.scaler = Scaler().fit(X)
        self.X = self.scaler.transform(X)
        self.Y = Y
        # m = number of rows, n = number of features
        self.m, self.n = self.X.shape
        # starting weight and bias
        self.w = np.zeros(self.n)
        self.b = 0
        # gradient descent
        for i in range(self.no_of_iterations):
            self.update_weights()
        return self

    def update_weights(self):
        # Y_hat formula (sigmoid)
        Y_hat = sigmoid(self.X.dot(self.w) + self.b)
        # derivatives
        dw = (1 / self.m) * np.dot(self.X.T, (Y_hat - self.Y))
        db = (1 / self.m) * np.sum(Y_hat - self.Y)
        # updating the weights and bias
        self.w = self.w - self.learning_rate * dw
        self.b = self.b - self.learning_rate * db

    # chance (0 to 1) that the case is class 1
    def predict_proba(self, X):
        X = self.scaler.transform(np.asarray(X, dtype=float))
        p = sigmoid(X.dot(self.w) + self.b)
        return np.column_stack([1 - p, p])

    # decision boundary at 0.5
    def predict(self, X):
        return np.where(self.predict_proba(X)[:, 1] > 0.5, 1, 0)