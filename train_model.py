import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv1D,
    MaxPooling1D,
    Flatten,
    Dense
)

# -----------------------------
# LOAD DATASET
# -----------------------------

data = pd.read_csv(
    "dataset/promoters.data",
    header=None
)

data.columns = ['Label', 'Name', 'Sequence']

# -----------------------------
# CLEAN DATA
# -----------------------------

data['Sequence'] = data['Sequence'].str.replace('\t', '')
data['Sequence'] = data['Sequence'].str.replace(' ', '')
data['Sequence'] = data['Sequence'].str.upper()

# -----------------------------
# ONE-HOT ENCODING
# -----------------------------

mapping = {
    'A': [1,0,0,0],
    'T': [0,1,0,0],
    'G': [0,0,1,0],
    'C': [0,0,0,1]
}

def encode_sequence(seq):
    return [mapping[n] for n in seq]

X = np.array([
    encode_sequence(seq)
    for seq in data['Sequence']
])

# Labels
y = np.array([
    1 if label == '+' else 0
    for label in data['Label']
])

# -----------------------------
# SPLIT DATA
# -----------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# -----------------------------
# BUILD CNN MODEL
# -----------------------------

model = Sequential()

model.add(
    Conv1D(
        filters=64,
        kernel_size=3,
        activation='relu',
        input_shape=(57,4)
    )
)

model.add(
    MaxPooling1D(pool_size=2)
)

model.add(
    Flatten()
)

model.add(
    Dense(64, activation='relu')
)

model.add(
    Dense(1, activation='sigmoid')
)

# -----------------------------
# COMPILE MODEL
# -----------------------------

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# -----------------------------
# TRAIN MODEL
# -----------------------------

history = model.fit(
    X_train,
    y_train,
    epochs=10,
    batch_size=8,
    validation_data=(X_test, y_test)
)

# -----------------------------
# EVALUATE MODEL
# -----------------------------

loss, accuracy = model.evaluate(
    X_test,
    y_test
)

print("\nTest Accuracy:", accuracy)

# -----------------------------
# SAVE MODEL
# -----------------------------

model.save("dna_cnn_model.h5")

print("\nModel Saved Successfully!")
import matplotlib.pyplot as plt

# -----------------------------
# ACCURACY GRAPH
# -----------------------------

plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])

plt.title('Model Accuracy')

plt.xlabel('Epoch')
plt.ylabel('Accuracy')

plt.legend([
    'Training Accuracy',
    'Validation Accuracy'
])

plt.show()
# -----------------------------
# LOSS GRAPH
# -----------------------------

plt.figure()

plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])

plt.title('Model Loss')

plt.xlabel('Epoch')
plt.ylabel('Loss')

plt.legend([
    'Training Loss',
    'Validation Loss'
])

plt.show()
from sklearn.metrics import confusion_matrix
import seaborn as sns

# -----------------------------
# CONFUSION MATRIX
# -----------------------------

# Predict classes
y_pred = model.predict(X_test)

# Convert probabilities to 0/1
y_pred_classes = (y_pred > 0.5).astype(int)

# Create confusion matrix
cm = confusion_matrix(
    y_test,
    y_pred_classes
)

# Plot matrix
plt.figure(figsize=(5,5))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues'
)

plt.title('Confusion Matrix')

plt.xlabel('Predicted')
plt.ylabel('Actual')

plt.show()