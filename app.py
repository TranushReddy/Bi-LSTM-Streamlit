import numpy as np
import streamlit as st
import tensorflow as tf

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer

# -------------------------------------------------
# Page Configuration (must be first Streamlit command)
# -------------------------------------------------
st.set_page_config(
    page_title="Bi-LSTM Next Word Predictor",
    page_icon="✍️",
    layout="centered"
)

MODEL_PATH = "model/next_word_bilstm.keras"

# -------------------------------------------------
# Load model and recreate tokenizer
# -------------------------------------------------
@st.cache_resource
def load_resources():
    model = load_model(MODEL_PATH)

    # Load the same dataset used during training
    path = tf.keras.utils.get_file(
        fname="nietzsche.txt",
        origin="https://s3.amazonaws.com/text-datasets/nietzsche.txt"
    )

    with open(path, "r", encoding="utf-8") as f:
        text = f.read().lower()

    tokenizer = Tokenizer()
    tokenizer.fit_on_texts([text])

    # Recompute max sequence length
    input_sequences = []

    for line in text.split("\n"):
        token_list = tokenizer.texts_to_sequences([line])[0]

        for i in range(1, len(token_list)):
            input_sequences.append(token_list[: i + 1])

    max_sequence_len = max(len(seq) for seq in input_sequences)

    return model, tokenizer, max_sequence_len


model, tokenizer, max_sequence_len = load_resources()

# -------------------------------------------------
# Predict one next word
# -------------------------------------------------
def predict_next_word(seed_text):
    token_list = tokenizer.texts_to_sequences([seed_text])[0]

    token_list = pad_sequences(
        [token_list],
        maxlen=max_sequence_len - 1,
        padding="pre"
    )

    prediction = model.predict(token_list, verbose=0)
    predicted_index = np.argmax(prediction)

    for word, index in tokenizer.word_index.items():
        if index == predicted_index:
            return word

    return ""


# -------------------------------------------------
# Generate text
# -------------------------------------------------
def generate_text(seed_text, num_words):
    generated = seed_text

    for _ in range(num_words):
        next_word = predict_next_word(generated)

        if next_word == "":
            break

        generated += " " + next_word

    return generated


# -------------------------------------------------
# Streamlit UI
# -------------------------------------------------
st.title("✍️ Bi-LSTM Next Word Prediction")

st.write("Enter some text and let the Bi-LSTM model predict the next words.")

seed_text = st.text_input(
    "Enter text",
    placeholder="Example: the world"
)

num_words = st.slider(
    "Words to generate",
    min_value=1,
    max_value=20,
    value=5
)

if st.button("Generate"):
    if seed_text.strip():
        output = generate_text(seed_text.lower(), num_words)

        st.success(output)
    else:
        st.warning("Please enter some text.")