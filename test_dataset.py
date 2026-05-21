import pandas as pd

data = pd.read_csv(
    "dataset/promoters.data",
    header=None
)

print(data.head())