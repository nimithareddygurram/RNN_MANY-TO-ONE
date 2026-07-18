import os
import pickle
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

DATA_PATH = "data/sentiment.csv"
TOKENIZER_PATH = "models/tokenizer.pkl"
CONFIG_PATH = "models/config.pkl"

def prepare_data():
    df = pd.read_csv(DATA_PATH)
    texts = df["text"].astype(str).tolist()
    labels = df["label"].map({"negative": 0, "positive": 1}).values

    tokenizer = Tokenizer(num_words=5000, oov_token="<OOV>")
    tokenizer.fit_on_texts(texts)
    sequences = tokenizer.texts_to_sequences(texts)
    max_len = max(len(x) for x in sequences)
    X = pad_sequences(sequences, maxlen=max_len, padding="post", truncating="post")

    X_train, X_test, y_train, y_test = train_test_split(
        X, labels, test_size=0.25, random_state=42, stratify=labels
    )

    os.makedirs("models", exist_ok=True)
    with open(TOKENIZER_PATH, "wb") as f:
        pickle.dump(tokenizer, f)
    with open(CONFIG_PATH, "wb") as f:
        pickle.dump({"max_len": max_len, "vocab_size": min(5000, len(tokenizer.word_index)+1)}, f)

    return X_train, X_test, y_train, y_test

if __name__ == "__main__":
    X_train, X_test, y_train, y_test = prepare_data()
    print("Train:", X_train.shape, "Test:", X_test.shape)
