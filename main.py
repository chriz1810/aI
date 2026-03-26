from fastapi import FastAPI
from pydantic import BaseModel
import joblib

app = FastAPI(title="Twitter Sentiment API")

# Load the model we just trained
model = joblib.load('model.joblib')

# Define the input data format
class TweetInput(BaseModel):
    text: str

# Define the output data format
class PredictionOutput(BaseModel):
    sentiment: str

@app.get("/")
def read_root():
    return {"message": "Service is up! Send a POST request to /predict."}

@app.post("/predict", response_model=PredictionOutput)
def predict_sentiment(tweet: TweetInput):
    # Predict the sentiment
    prediction = model.predict([tweet.text])[0]
    return {"sentiment": str(prediction)}