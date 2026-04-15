from fastapi import FastAPI
from transformers import pipeline
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

app = FastAPI()

# Lightweight AI Model load karein
classifier = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")

@app.get("/health")
def health_check():
    return {"status": "healthy"}

@app.get("/predict")
def predict(text: str):
    result = classifier(text)
    return {"input": text, "result": result[0]}

# Frontend serve karne ke liye
@app.get("/")
def read_index():
    return FileResponse('index.html')