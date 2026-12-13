import numpy as np
from config import MY_DTYPE
from sklearn.datasets import load_svmlight_file

def cexp(x):
    return np.exp(np.clip(x, -700, 700))

def sigmoid(x):
    return 1 / (1 + cexp(-x))

class LogisticRegression:
    def __init__(self, X: np.array, y: np.array, lambda_: float = 0.):
        self.X = X
        self.y = y
        self.lambda_ = lambda_
    
    @staticmethod
    def load_from_file(path: str, lambda_: float):
        X, y = load_svmlight_file(path, dtype=MY_DTYPE)
        X = X.toarray()
        return LogisticRegression(X, y, lambda_)
    
    def inference(self, weights: np.array, indices: list = None):
        """
        Probabilities of the corresponding instances being part of positive class.
        """
        if indices:
            return sigmoid(self.X[indices] @ weights)
        
        return sigmoid(self.X @ weights)
    
    def __count_corrects(self, weights):
        preds = np.where(self.X @ weights > 0, 1, -1)
        preds = np.abs((preds + self.y))/2
        return np.sum(preds)

    def accuracy(self, weights: np.array):
        return self.__count_corrects(weights) / self.X.shape[0]
    
    def accuracy_fraction(self, weights: np.array):
        """
        Returns a string of format 'correct / total' instead of a decimal number representing accuracy.
        """
        return f'{int(self.__count_corrects(weights))} / {self.X.shape[0]}'

    def loss_separated(self, weights: np.array):
        """
        Returns the tuple (loss, lambda * regularizer)
        """
        z = -self.y * (self.X @ weights)
        z = np.logaddexp(0, z)          # for numerical stability
        z = np.mean(z)
        return z, self.lambda_ * np.dot(weights, weights)
    
    def loss(self, weights: np.array):
        return sum(self.loss_separated(weights))

    def gradient(self, weights: np.array):
        r = -self.y * (self.X @ weights)
        r = -self.y * sigmoid(r)
        return np.dot(self.X.T, r) / self.X.shape[0] + 2 * self.lambda_ * weights

    def loss_and_gradient(self, weights: np.array):
        n = self.X.shape[0]

        z = -self.y * (self.X @ weights)

        log_term = np.mean(np.logaddexp(0, z))
        reg = self.lambda_ * np.dot(weights, weights)
        loss = log_term + reg

        r = -self.y * sigmoid(z)
        grad = self.X.T @ r / n + 2 * self.lambda_ * weights

        return loss, grad

    def feature_size(self):
        """
        Returns the dimension of the feature space of the dataset (aka the dimension of a single vector).
        """
        return self.X.shape[1]

    def standard_scaling(self):
        """
        Transforms each feature column c of X as c' = (c-m) / d.
        Where m = mean(c) and d = std(c).
        """
        m = self.X.mean(axis=0)
        d = self.X.std(axis=0)
        d = np.where(d == 0, 1., d)
        self.X = (self.X - m) / d
        return self

    def min_max_scaling(self):
        """
        Transforms each feature column c of X as c' = (c-m) / (M-m).
        Where m = min(c) and M = max(c).
        """
        m = self.X.min(axis=0)
        M = self.X.max(axis=0)
        self.X = (self.X - m) / (M - m)
        return self

    def row_norm(self):
        """
        L2 row wise normalization of each instance of the dataset.
        """
        self.X /= np.linalg.norm(self.X, axis=1, keepdims=True)
        return self

    def remove_constant_columns(self):
        mask = (self.X != self.X[0]).any(axis=0)
        self.X = self.X[:, mask]
        return self

    def get_chance_level(self):
        """
        Gives the ratio of the majority class in the dataset. Assuming dataset is binary.
        """
        pos, _, neg = np.bincount(self.y.astype(np.int64) + 1)
        if pos > neg:
            return pos / (pos + neg)
        return neg / (pos + neg)

    def add_bias(self):
        """
        Adds a column of 1 to X to account for bias in the model.
        It is recommended to call this method after **remove_constant_columns**
        """
        self.X = np.hstack([self.X, np.ones((self.X.shape[0], 1))])
        return self