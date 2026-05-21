import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

# Load dataset
data = pd.read_csv(
    "dataset/promoters.data",
    header=None
)

# Rename columns
data.columns = ['Label', 'Name', 'Sequence']

# Clean sequences
data['Sequence'] = data['Sequence'].str.replace('\t', '')
data['Sequence'] = data['Sequence'].str.replace(' ', '')
data['Sequence'] = data['Sequence'].str.upper()

# One-hot encoding map
mapping = {
    'A': [1,0,0,0],
    'T': [0,1,0,0],
    'G': [0,0,1,0],
    'C': [0,0,0,1]
}

# Encode sequence function
def encode_sequence(seq):
    return [mapping[nucleotide] for nucleotide in seq]

# Encode all sequences
X = np.array([
    encode_sequence(seq)
    for seq in data['Sequence']
])

# Convert labels
y = np.array([
    1 if label == '+' else 0
    for label in data['Label']
])

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Print shapes
print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)

print("\ny_train shape:", y_train.shape)
print("y_test shape:", y_test.shape)