import pickle
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences

def load_resources():
    model = tf.keras.models.load_model("models/sentiment_rnn.keras")
    with open("models/tokenizer.pkl", "rb") as f:
        tokenizer = pickle.load(f)
    with open("models/config.pkl", "rb") as f:
        config = pickle.load(f)
    return model, tokenizer, config

def predict_sentiment(text):
    model, tokenizer, config = load_resources()
    seq = tokenizer.texts_to_sequences([text])
    x = pad_sequences(seq, maxlen=config["max_len"], padding="post", truncating="post")
    score = float(model.predict(x, verbose=0)[0][0])
    label = "Positive" if score >= 0.5 else "Negative"
    confidence = score if label == "Positive" else 1-score
    return label, confidence*100

if __name__ == "__main__":
    text = input("Enter review: ")
    label, confidence = predict_sentiment(text)
    print(label, f"{confidence:.2f}%")
