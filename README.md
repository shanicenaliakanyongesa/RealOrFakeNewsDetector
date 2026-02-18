# Fake News Detector

A machine learning project to detect fake vs real news articles using text classification.

## Project Overview

This project uses machine learning (Logistic Regression) to classify news articles as REAL or FAKE based on:
- Article title and text content (using TF-IDF vectorization)
- Numeric features: word count, character count, title length
- Categorical features: news source, topic category

## Current Status

### Model Performance
- **Training Accuracy**: 100% (on test set)
- **Model**: Logistic Regression
- **Features**: 93 total (88 TF-IDF + 5 numeric features)

### ⚠️ Important Finding: Dataset Issue

**The current model has a fundamental limitation due to the training dataset.**

After investigation, we discovered that the training dataset (`fake_news_dataset_4000_rows.csv`) contains **synthetic/placeholder text** rather than real news articles:

- **REAL news samples**: "This article discusses Technology Update 3..." 
- **FAKE news samples**: "This article discusses Conspiracy Update 2..."

This means:
1. The model learns to associate **title patterns** with labels (e.g., "Technology Update" = REAL, "Conspiracy" = FAKE)
2. It does NOT learn to analyze actual news content for truthfulness
3. The 100% accuracy is due to memorizing title patterns, not genuine content analysis

### Example of Current Behavior

| Input | Expected | Actual |
|-------|----------|--------|
| Title: "Technology Update 3", Text: "AI took two people to the moon" | FAKE | REAL (99.76%) |
| Title: "BREAKING: Scientists Discover Cure for Death" | FAKE | FAKE (100%) |
| Title: "Government Announces New Economic Policy" | Could be REAL | FAKE (99.57%) |

## Files in This Project

- `fake_news_detector.ipynb` - Main Jupyter notebook with model training code
- `fake_news_dataset_4000_rows.csv` - Training dataset (4000 samples)
- `fake_news_model.pkl` - Trained model
- `tfidf_vectorizer.pkl` - TF-IDF vectorizer
- `source_encoder.pkl` - Label encoder for news sources
- `topic_encoder.pkl` - Label encoder for topics
- `retrain_model.py` - Script to retrain the model
- `test_model.py` / `test_model2.py` - Test scripts

## How to Use the Model

```
python
import joblib
import numpy as np
import re
from scipy.sparse import hstack

# Load models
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

def predict_news(title, text, source, topic, word_count, char_count, title_length):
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
    
    return {
        'prediction': 'REAL' if prediction == 1 else 'FAKE',
        'confidence': max(probability) * 100
    }

# Example usage
result = predict_news(
    title="Your News Title",
    text="Your news article content here...",
    source="BBC News",
    topic="Technology",
    word_count=100,
    char_count=500,
    title_length=20
)
print(result)
```

## Recommendations for Improvement

### 1. Get a Better Dataset
The most critical fix is to obtain a dataset with **real news articles**:
- Use datasets like Kaggle's "Fake and Real News Dataset"
- ISOT Fake News Dataset
- Or collect real news from reliable sources

### 2. Improve Feature Engineering
- Add more text features (sentiment, readability scores)
- Extract named entities
- Add source credibility scores

### 3. Try Different Models
- Gradient Boosting
- Random Forest
- Neural Networks (for larger datasets)

### 4. Cross-Validation
- Use k-fold cross-validation to get more reliable performance estimates

## Conclusion

The current model works for its designed purpose (learning title patterns in the synthetic dataset), but would need a proper real-world dataset to accurately detect fake news in the wild. The fundamental issue is not with the model architecture, but with the training data quality.

---


