import joblib
import numpy as np
import re
from scipy.sparse import hstack

# Load the saved models
model = joblib.load('fake_news_model.pkl')
tfidf = joblib.load('tfidf_vectorizer.pkl')
source_encoder = joblib.load('source_encoder.pkl')
topic_encoder = joblib.load('topic_encoder.pkl')

def clean_text(text):
    text = text.lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# Test with a NEW title that wasn't in training
title = 'BREAKING: Aliens Land in New York'
text = 'AI took two people to the moon.'
source = 'BBC News'
topic = 'Technology'
word_count = 29
char_count = 210
title_length = 19

clean_title = clean_text(title)
clean_text_content = clean_text(text)
combined = clean_title + ' ' + clean_text_content

tfidf_text = tfidf.transform([combined])
source_enc = source_encoder.transform([source])[0]
topic_enc = topic_encoder.transform([topic])[0]
numeric = np.array([[word_count, char_count, title_length, source_enc, topic_enc]])
features = hstack([tfidf_text, numeric])

prediction = model.predict(features)[0]
probability = model.predict_proba(features)[0]

print('Title:', title)
print('Text:', text)
result = 'REAL' if prediction == 1 else 'FAKE'
print('Result:', result)
print('Confidence:', max(probability) * 100, '%')
print('Fake:', probability[0]*100, '%, Real:', probability[1]*100, '%')
