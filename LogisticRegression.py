import numpy as np

from Dataset import Dataset
my_dtype = np.double

def sigmoid(x):
    x = np.clip(x, -700, 700)
    return 1 / (1 + np.exp(-x))
    
class LogisticRegression:
    def __init__(self, dataset, regularizer_constant=1):
        self.X = dataset.instance_matrix
        self.y = dataset.targets
        self.regularizer_constant = regularizer_constant
    
    @staticmethod
    def load_from_file(dataset_name, regularizer_constat=1):
        return LogisticRegression(Dataset.load_from_file(dataset_name), regularizer_constat)
    
    @staticmethod
    def load_from_url(url, regularizer_constant=1):
        return LogisticRegression(Dataset.load_from_url(url), regularizer_constant)
    
    def rescale(self, eps=1e-15):
        m = self.X.min(axis=0)
        M = self.X.max(axis=0)
        self.X = (self.X - m) / (M - m + eps)
        return self
    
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

    def loss(self, weights):
        z = np.dot(self.X, weights)
        z = -self.y * z
        z = np.clip(z, -700, 700)
        z = np.exp(z)
        z = z + 1
        z = np.log(z)
        z = np.sum(z)
        return z + self.regularizer_constant * np.dot(weights, weights) # l2 regularizer

    def gradient(self, weights):
        r = np.dot(self.X, weights)
        r = - self.y * r
        r = sigmoid(r)
        r = self.y * r
        return -np.dot(self.X.T, r) + 2 * self.regularizer_constant * weights # l2 regularizer derived

    def feature_size(self):
        return self.X.shape[1]