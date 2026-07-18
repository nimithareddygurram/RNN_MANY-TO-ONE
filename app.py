import streamlit as st
from src.predict import predict_sentiment

st.set_page_config(page_title="SentimentPulse AI", page_icon="💬", layout="wide")
st.markdown("""
<style>
.stApp{background:linear-gradient(135deg,#07111f,#10162a,#080c18)}
.hero{text-align:center;font-size:52px;font-weight:900;background:linear-gradient(90deg,#38bdf8,#c084fc);-webkit-background-clip:text;-webkit-text-fill-color:transparent}
.card{padding:25px;border:1px solid rgba(148,163,184,.2);border-radius:20px;background:rgba(15,23,42,.75)}
.stButton>button{width:100%;border-radius:12px;height:48px}
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.title("💬 SentimentPulse AI")
    page = st.radio("Navigation", ["🏠 Home","🔮 Analyze Sentiment","🧠 How It Works","🏗️ Architecture","📚 Project Details"])
    st.info("Many-to-One\n\nMany input words → One sentiment\n\nRecurrent layer: SimpleRNN only")

st.markdown('<div class="hero">SentimentPulse AI</div>', unsafe_allow_html=True)
st.caption("Many-to-One Sentiment Classification using Simple RNN")

if page == "🏠 Home":
    st.markdown('<div class="card"><h2>Welcome</h2><p>This project reads a sequence of words and produces one final sentiment: Positive or Negative.</p></div>', unsafe_allow_html=True)
    st.code("Many Words → Embedding → SimpleRNN → One Output")
elif page == "🔮 Analyze Sentiment":
    text = st.text_area("Enter a review", "This movie was absolutely amazing and enjoyable.")
    if st.button("🚀 Analyze with Simple RNN"):
        if text.strip():
            label, confidence = predict_sentiment(text)
            st.success(f"Prediction: {label}")
            st.metric("Confidence", f"{confidence:.2f}%")
        else:
            st.warning("Enter some text.")
elif page == "🧠 How It Works":
    st.markdown("### Flow\n1. Text is tokenized.\n2. Tokens are padded.\n3. Embedding creates word vectors.\n4. SimpleRNN reads the word sequence.\n5. The final hidden representation is classified as Positive or Negative.")
elif page == "🏗️ Architecture":
    st.code("""Review (many words)
      ↓
Tokenizer + Padding
      ↓
Embedding
      ↓
SimpleRNN (64)
      ↓
Dense (32)
      ↓
Sigmoid
      ↓
Positive / Negative (one output)""")
elif page == "📚 Project Details":
    st.markdown("### Objective\nDemonstrate a **Many-to-One** RNN architecture using sentiment analysis.\n\n### Evaluation\nAccuracy, precision, recall, F1-score, and confusion matrix.\n\n> The included dataset is a tiny demo dataset. Replace it with a larger real dataset for meaningful model performance.")
