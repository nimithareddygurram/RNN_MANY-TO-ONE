import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, SimpleRNN, Dense, Dropout
from src.preprocess import prepare_data
import pickle

tf.random.set_seed(42)
X_train, X_test, y_train, y_test = prepare_data()

with open("models/config.pkl", "rb") as f:
    config = pickle.load(f)

model = Sequential([
    Embedding(config["vocab_size"], 64),
    SimpleRNN(64, activation="tanh"),
    Dropout(0.2),
    Dense(32, activation="relu"),
    Dense(1, activation="sigmoid")
])

model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
model.fit(X_train, y_train, validation_split=0.2, epochs=30, batch_size=4, verbose=1)
model.save("models/sentiment_rnn.keras")

loss, acc = model.evaluate(X_test, y_test, verbose=0)
print(f"Test Accuracy: {acc*100:.2f}%")
