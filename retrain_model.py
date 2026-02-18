import pandas as pd
import numpy as np
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from scipy.sparse import hstack
import joblib

# Load the dataset
df = pd.read_csv('fake_news_dataset_4000_rows.csv')
print("Dataset Shape:", df.shape)

# Text cleaning function
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# Apply text cleaning
df['clean_title'] = df['title'].apply(clean_text)
df['clean_text'] = df['text'].apply(clean_text)
df['combined_text'] = df['clean_title'] + ' ' + df['clean_text']

# Create and fit TF-IDF vectorizer
print("\nCreating TF-IDF vectorizer...")
tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), stop_words='english')
tfidf_features = tfidf.fit_transform(df['combined_text'])
print(f"TF-IDF Features Shape: {tfidf_features.shape}")

# Encode categorical features
source_encoder = LabelEncoder()
df['source_encoded'] = source_encoder.fit_transform(df['source'])

topic_encoder = LabelEncoder()
df['topic_encoded'] = topic_encoder.fit_transform(df['topic'])

print(f"Source Categories: {source_encoder.classes_}")
print(f"Topic Categories: {topic_encoder.classes_}")

# Combine all features
numeric_features = df[['word_count', 'char_count', 'title_length', 'source_encoded', 'topic_encoded']].values
X = hstack([tfidf_features, numeric_features])
y = df['label'].values

print(f"\nFinal Feature Matrix Shape: {X.shape}")
print(f"Target Shape: {y.shape}")

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(f"Training Set Size: {X_train.shape[0]}")
print(f"Testing Set Size: {X_test.shape[0]}")

# Train Logistic Regression model
print("\nTraining Logistic Regression...")
model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"\nModel Accuracy: {accuracy:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Fake', 'Real']))

# Save the model and vectorizers
joblib.dump(model, 'fake_news_model.pkl')
print("\nModel saved as 'fake_news_model.pkl'")

joblib.dump(tfidf, 'tfidf_vectorizer.pkl')
print("TF-IDF vectorizer saved as 'tfidf_vectorizer.pkl'")

joblib.dump(source_encoder, 'source_encoder.pkl')
joblib.dump(topic_encoder, 'topic_encoder.pkl')
print("Encoders saved!")

# Test with the problematic text
print("\n" + "="*60)
print("TESTING WITH PROBLEMATIC TEXT:")
print("="*60)

# Test 1: Original test case
title = "Technology Update 3"
text = "AI took two people to the moon."
source = "BBC News"
topic = "Technology"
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

print(f"\nTest 1:")
print(f"Title: {title}")
print(f"Text: {text}")
print(f"Result: {'REAL' if prediction == 1 else 'FAKE'}")
print(f"Confidence: {max(probability) * 100:.2f}%")
print(f"Fake: {probability[0]*100:.2f}%, Real: {probability[1]*100:.2f}%")

# Test 2: Clearly fake news
title2 = "BREAKING: Scientists Discover Cure for Death"
text2 = "Researchers have found a way to make humans immortal by drinking coffee."
source2 = "ViralNow"
topic2 = "Health"
word_count2 = 25
char_count2 = 180
title_length2 = 40

clean_title2 = clean_text(title2)
clean_text_content2 = clean_text(text2)
combined2 = clean_title2 + ' ' + clean_text_content2

tfidf_text2 = tfidf.transform([combined2])
source_enc2 = source_encoder.transform([source2])[0]
topic_enc2 = topic_encoder.transform([topic2])[0]
numeric2 = np.array([[word_count2, char_count2, title_length2, source_enc2, topic_enc2]])
features2 = hstack([tfidf_text2, numeric2])

prediction2 = model.predict(features2)[0]
probability2 = model.predict_proba(features2)[0]

print(f"\nTest 2:")
print(f"Title: {title2}")
print(f"Text: {text2}")
print(f"Result: {'REAL' if prediction2 == 1 else 'FAKE'}")
print(f"Confidence: {max(probability2) * 100:.2f}%")
print(f"Fake: {probability2[0]*100:.2f}%, Real: {probability2[1]*100:.2f}%")

# Test 3: Clearly real news
title3 = "Government Announces New Economic Policy"
text3 = "The government has announced a new economic policy to help small businesses."
source3 = "BBC News"
topic3 = "Economy"
word_count3 = 20
char_count3 = 150
title_length3 = 30

clean_title3 = clean_text(title3)
clean_text_content3 = clean_text(text3)
combined3 = clean_title3 + ' ' + clean_text_content3

tfidf_text3 = tfidf.transform([combined3])
source_enc3 = source_encoder.transform([source3])[0]
topic_enc3 = topic_encoder.transform([topic3])[0]
numeric3 = np.array([[word_count3, char_count3, title_length3, source_enc3, topic_enc3]])
features3 = hstack([tfidf_text3, numeric3])

prediction3 = model.predict(features3)[0]
probability3 = model.predict_proba(features3)[0]

print(f"\nTest 3:")
print(f"Title: {title3}")
print(f"Text: {text3}")
print(f"Result: {'REAL' if prediction3 == 1 else 'FAKE'}")
print(f"Confidence: {max(probability3) * 100:.2f}%")
print(f"Fake: {probability3[0]*100:.2f}%, Real: {probability3[1]*100:.2f}%")

print("\n" + "="*60)
print("Model retraining completed successfully!")
print("="*60)
