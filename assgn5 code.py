import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import pickle

# Load dataset
df = pd.read_csv("twitter_training.csv")

# Keep only needed columns
df = df[['Tweet', 'Sentiment']].dropna()

# Rename columns
df.columns = ['tweet', 'label']

# Keep only positive and negative
df = df[df['label'].isin(['Positive', 'Negative'])]

# Convert labels to numbers
label_mapping = {"Positive": 1, "Negative": 0}
df['label'] = df['label'].map(label_mapping)

# Split
train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)

# TF-IDF
vectorizer = TfidfVectorizer(max_features=5000)
X_train = vectorizer.fit_transform(train_df['tweet'])
X_test = vectorizer.transform(test_df['tweet'])

y_train = train_df['label']
y_test = test_df['label']

# Train model
model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

# Save model
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

print("Model trained and saved successfully!")