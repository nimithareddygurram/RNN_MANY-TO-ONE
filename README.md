# 💬 SentimentPulse AI

A **Many-to-One Sentiment Analysis** project using a **Simple RNN**.

## Concept
Many input words → One sentiment output.

## Run
```bash
pip install -r requirements.txt
python -m src.train
python -m src.evaluate
python -m src.predict
streamlit run app.py
```

> The included CSV is only a small runnable demo. Use a larger sentiment dataset for serious training.
