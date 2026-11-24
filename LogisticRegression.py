import numpy as np
from config import mydtype
from Dataset import Dataset

def cexp(x):
    return np.exp(np.clip(x, -700, 700))

def sigmoid(x):
    return 1 / (1 + cexp(-x))

class LogisticRegression:
    def __init__(self, dataset, regularizer_constant=1):
        self.X = dataset.X
        self.y = dataset.y
        self.regularizer_constant = regularizer_constant
    
    @staticmethod
    def load_from_file(dataset_name, regularizer_constat=1):
        return LogisticRegression(Dataset.load_from_file(dataset_name), regularizer_constat)
    
    @staticmethod
    def load_from_url(url, regularizer_constant=1):
        return LogisticRegression(Dataset.load_from_url(url), regularizer_constant)
    
    def inference(self, weights, instance_index):
        """Outputs probabilities of a single element being part of positive class."""
        return sigmoid(np.dot(weights, self.X[instance_index]))
    
    def __count_corrects(self, weights):
        preds = sigmoid(np.dot(self.X, weights))
        to_prediction = np.vectorize(lambda x: 1 if x > 0.5 else -1)
        preds = to_prediction(preds)
        preds = np.abs((preds + self.y))/2
        return np.sum(preds)

    def accuracy(self, weights):
        return self.__count_corrects(weights) / self.X.shape[0]
    
    def accuracy_fraction(self, weights):
        return f'{int(self.__count_corrects(weights))} / {self.X.shape[0]}'

    def loss_separated(self, weights):
        z = -self.y * np.dot(self.X, weights)
        z = np.logaddexp(0, z)          # for numerical stability
        z = np.mean(z)
        return z, self.regularizer_constant * np.dot(weights, weights)
    
    def loss(self, weights):
        return sum(self.loss_separated(weights))

    def gradient(self, weights):
        r = -self.y * np.dot(self.X, weights)
        r = -self.y * sigmoid(r)
        return np.dot(self.X.T, r) / self.X.shape[0] + 2 * self.regularizer_constant * weights

    def feature_size(self):
        return self.X.shape[1]

    def standard_scaling(self):
        m = self.X.mean(axis=0)
        d = self.X.std(axis=0)
        d = np.where(d == 0, 1., d)
        self.X = (self.X - m) / d
        return self