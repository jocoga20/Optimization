from urllib.request import urlretrieve
import numpy as np
from numpy import double as my_dtype

class Dataset:
    def __init__(self, instance_matrix, targets):
        self.instance_matrix = instance_matrix
        self.targets = self.__correct_targets(targets)
    
    def __correct_targets(self, targets):
        """Check if targets are binary. Transforms targets to {-1, 1} if needed.
        With two numbers, the minimum becomes -1 and the maximum becomes 1."""
        unique_targets = np.unique(targets)
        if unique_targets.size != 2:
            raise RuntimeError('Number of classes found different from 2. Classification has to be binary.')
        a = targets.min()
        b = targets.max()

        if a != -1 or b != 1:   # transforms to {-1, 1} if needed
            m = 2 / (b - a)
            q = 1 - m * b
            targets = targets * m + q
    
        return targets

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
        targets = []
        matrix = []
        max_len = 0
        
        with open(filename, 'r') as file:
            for line in file.readlines():
                line = line.strip().replace('  ', ' ').split(' ')
                targets.append(float(line[0]))
                row = Dataset.__extract_features(line[1:])
                max_len = max(max_len, len(row))
                matrix.append(row)

        matrix = [Dataset.__zero_fill_end_row(row, max_len) for row in matrix]
        
        return Dataset(np.array(matrix, dtype=my_dtype), np.array(targets, dtype=my_dtype))
    
    @staticmethod
    def load_from_url(url):
        filename, _ = urlretrieve(url)
        return Dataset.__file_to_dataset(filename)
    
    @staticmethod
    def load_from_file(filename):
        return Dataset.__file_to_dataset(filename)
    
    def feature_number(self):
        return self.instance_matrix.shape[1]

    def normalize_columns(self):
        m, M = self.instance_matrix.min(axis=0), self.instance_matrix.max(axis=0)
        self.instance_matrix = (self.instance_matrix - m) / (M - m) # broadcast over columns