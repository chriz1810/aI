import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
import joblib

print("Loading data...")
# The Kaggle dataset usually has no headers. Columns: ID, Entity, Sentiment, Text
df = pd.read_csv('twitter_training.csv', names=['id', 'entity', 'sentiment', 'text'])
df.dropna(subset=['text'], inplace=True)

# To ensure it trains in under 1 minute for your deadline, we'll take a sample
df = df.sample(20000, random_state=42) 

X = df['text']
y = df['sentiment']

print("Training model...")
# Create a simple pipeline: text vectorizer -> logistic regression
model = make_pipeline(TfidfVectorizer(max_features=3000), LogisticRegression(max_iter=100))
model.fit(X, y)

joblib.dump(model, 'model.joblib')
print("Model saved to model.joblib! You are ready to build the API.")