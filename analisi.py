import pandas as pd

df = pd.read_csv('result_rc.csv', index_col=False)
print('BEST ACCURACY')
print(df.loc[df.groupby('dataset')['accuracy'].idxmax()], end='\n\n')

print('BEST LOSS')
print(df.loc[df.groupby('dataset')['loss'].idxmin()])
