from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
import numpy as np

app = Flask(__name__)

# Load trained model
model = load_model("dna_cnn_model.h5")

# One-hot encoding map
mapping = {
    'A': [1,0,0,0],
    'T': [0,1,0,0],
    'G': [0,0,1,0],
    'C': [0,0,0,1]
}

# Encode sequence
def encode_sequence(seq):
    return np.array([
        mapping[n]
        for n in seq
    ])

@app.route('/', methods=['GET', 'POST'])
def home():

    prediction = ""

    if request.method == 'POST':

        sequence = request.form['sequence']

        sequence = sequence.upper().strip()

        # -----------------------------
        # VALIDATION
        # -----------------------------

        valid_chars = {'A', 'T', 'G', 'C'}

        if len(sequence) != 57:

            prediction = "Error: DNA sequence must contain exactly 57 characters."

        elif not all(char in valid_chars for char in sequence):

            prediction = "Error: Only A, T, G, C characters are allowed."

        else:

            # Encode sequence
            encoded = encode_sequence(sequence)

            encoded = encoded.reshape(1,57,4)

            # Predict
            result = model.predict(encoded)

            if result[0][0] > 0.5:

                prediction = "Promoter Sequence Detected"

            else:

                prediction = "Non-Promoter Sequence"

    return render_template(
        'index.html',
        prediction=prediction
    )

if __name__ == '__main__':
    app.run(debug=True)