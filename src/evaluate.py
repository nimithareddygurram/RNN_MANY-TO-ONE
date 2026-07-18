import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from src.preprocess import prepare_data

_, X_test, _, y_test = prepare_data()
model = tf.keras.models.load_model("models/sentiment_rnn.keras")
pred = (model.predict(X_test, verbose=0).reshape(-1) >= 0.5).astype(int)

print(f"Accuracy: {accuracy_score(y_test, pred)*100:.2f}%")
print("\nClassification Report:\n", classification_report(y_test, pred, target_names=["Negative","Positive"]))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, pred))
