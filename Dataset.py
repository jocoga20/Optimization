from urllib.request import urlretrieve
import numpy as np
from numpy import double as my_dtype

class Dataset:
    def __init__(self, instance_matrix, targets):
        self.instance_matrix = instance_matrix
        self.targets = self.correct_targets(targets)
    
    def correct_targets(self, targets):
        unique_targets = np.unique(targets)
        if unique_targets.size != 2:
            raise RuntimeError('La classificazione è binaria. Devono esserci solo due classi')
        a = targets.min()
        b = targets.max()

        if a != -1 or b != 1:
            m = 2 / (b - a)
            q = 1 - m * b
            targets = targets * m + q
    
        return targets
    
    def __zero_fill_end_row(row, max_len):
        row_len = len(row)
        return row + [.0] * (max_len - row_len)

    def extract_features(features):
        last_number = 0
        row = []
        for feature in features:
            number, value = feature.split(':')
            number = int(number)
            value = float(value)
            zero_fill = number - last_number - 1
            row += [.0] * zero_fill
            row.append(value)
            last_number = number
        return row

    def __file_to_dataset(filename):
        targets = []
        matrix = []
        max_len = 0
        
        with open(filename, 'r') as file:
            for line in file.readlines():
                line = line.strip().replace('  ', ' ').split(' ')
                targets.append(float(line[0]))
                row = Dataset.extract_features(line[1:])
                max_len = max(max_len, len(row))
                
                matrix.append(row)

        matrix = [Dataset.__zero_fill_end_row(row, max_len) for row in matrix]
        
        return Dataset(np.array(matrix, dtype=my_dtype), np.array(targets, dtype=my_dtype))

    def load_from_url(url):
        filename, _ = urlretrieve(url)
        return Dataset.__file_to_dataset(filename)
    
    def load_from_file(filename):
        return Dataset.__file_to_dataset(filename)
    
    def get_feature_number(self):
        return self.instance_matrix.shape[1]

    def normalize_column(self, i):
        m, M = self.instance_matrix[:,i].min(), self.instance_matrix[:,i].max()
        self.instance_matrix[:,i] = (self.instance_matrix[:,i] - m) / (M - m)

    def normalize_over_columns(self):
        for i in range(self.get_feature_number()):
            self.normalize_column(i)