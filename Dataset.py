from urllib.request import urlretrieve
import numpy as np
from config import mydtype

class Dataset:
    def __init__(self, X, y):
        self.X = X
        self.y = self.__correct_y(y)
    
    def __correct_y(self, y):
        """Check if y are binary. Transforms y to {-1, 1} if needed.
        With two numbers, the minimum becomes -1 and the maximum becomes 1."""
        unique_y = np.unique(y)
        if unique_y.size != 2:
            raise RuntimeError('Number of unique y != 2. Classification has to be binary.')
        a = y.min()
        b = y.max()

        y[y == a] = -1
        y[y == b] = 1
    
        return y

    @staticmethod
    def __extract_features(features):
        last_number = 0
        row = []
        for feature in features:
            number, value = feature.split(':')
            number = int(number)
            value = float(value)
            zero_fill = number - last_number - 1
            row += [0.] * zero_fill
            row.append(value)
            last_number = number
        return row

    @staticmethod
    def __zero_fill_end_row(row, max_len):
        row_len = len(row)
        return row + [0.] * (max_len - row_len)

    @staticmethod
    def __file_to_dataset(filename):
        y = []
        matrix = []
        max_len = 0
        
        with open(filename, 'r') as file:
            for line in file.readlines():
                line = line.strip().replace('  ', ' ').split(' ')
                y.append(float(line[0]))
                row = Dataset.__extract_features(line[1:])
                max_len = max(max_len, len(row))
                matrix.append(row)

        matrix = [Dataset.__zero_fill_end_row(row, max_len) for row in matrix]
        
        return Dataset(np.array(matrix, dtype=mydtype), np.array(y, dtype=mydtype))
    
    @staticmethod
    def load_from_url(url):
        filename, _ = urlretrieve(url)
        return Dataset.__file_to_dataset(filename)
    
    @staticmethod
    def load_from_file(filename):
        return Dataset.__file_to_dataset(filename)
    
    def min_max_scaling(self, min_div = 1e-16):
        m = self.X.min(axis=0)
        M = self.X.max(axis=0)
        div = M - m
        mask_div = div >= min_div
        
        self.X[:,mask_div] = (self.X[:,mask_div] - m[mask_div]) / div[mask_div]
        return self
    
    def standardization(self, min_div = 1e-16):
        m, s = self.X.mean(axis=0), self.X.std(axis=0)
        mask_div = s >= 1e-16
        self.X[:,mask_div] = (self.X[:,mask_div] - m[mask_div]) / s[mask_div]
        return self