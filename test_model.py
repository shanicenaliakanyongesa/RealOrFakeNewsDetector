import joblib
import numpy as np
import re
from scipy.sparse import hstack

# Load the saved models
model = joblib.load('fake_news_model.pkl')
tfidf = joblib.load('tfidf_vectorizer.pkl')
source_encoder = joblib.load('source_encoder.pkl')
topic_encoder = joblib.load('topic_encoder.pkl')

print('Models loaded successfully!')
print(f'Model type: {type(model)}')
print(f'TFIDF type: {type(tfidf)}')

# Test prediction with the same text from the notebook
def clean_text(text):
    text = text.lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

title = 'Technology Update 3'
text = 'AI took two people to the moon.'
source = 'BBC News'
topic = 'Technology'
word_count = 29
char_count = 210
title_length = 19

# Clean and combine
clean_title = clean_text(title)
clean_text_content = clean_text(text)
combined = clean_title + ' ' + clean_text_content

print(f'Combined text: {combined}')

# Transform using TF-IDF
tfidf_text = tfidf.transform([combined])
print(f'TFIDF shape: {tfidf_text.shape}')

# Encode categorical features
source_enc = source_encoder.transform([source])[0]
topic_enc = topic_encoder.transform([topic])[0]

# Combine features
numeric = np.array([[word_count, char_count, title_length, source_enc, topic_enc]])
features = hstack([tfidf_text, numeric])

# Predict
prediction = model.predict(features)[0]
probability = model.predict_proba(features)[0]

print(f'Prediction: {prediction}')
print(f'Probability: {probability}')
print(f'Result: {"REAL" if prediction == 1 else "FAKE"}')
print(f'Confidence: {max(probability) * 100:.2f}%')
