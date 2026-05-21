import pandas as pd
import numpy as np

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

# Function to encode sequence
def encode_sequence(seq):
    return [mapping[nucleotide] for nucleotide in seq]

# Encode first sequence
encoded = encode_sequence(data['Sequence'][0])

# Convert to numpy array
encoded_array = np.array(encoded)

print("Encoded Shape:")
print(encoded_array.shape)

print("\nFirst 5 Encoded Values:\n")
print(encoded_array[:5])