import pandas as pd

# Load dataset
data = pd.read_csv(
    "dataset/promoters.data",
    header=None
)

# Rename columns
data.columns = ['Label', 'Name', 'Sequence']

# Remove tabs and spaces
data['Sequence'] = data['Sequence'].str.replace('\t', '')
data['Sequence'] = data['Sequence'].str.replace(' ', '')

# Convert to uppercase
data['Sequence'] = data['Sequence'].str.upper()

# Show cleaned data
print(data.head())

# Show one sequence
print("\nSample DNA Sequence:\n")
print(data['Sequence'][0])