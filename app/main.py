import os
import signal
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from huggingface_hub import InferenceClient

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

SERVER_ID = os.environ.get("SERVER_ID", "Unknown")
HF_TOKEN = os.environ.get("HF_TOKEN")

# Hugging Face Inference API se fast model connect karein
client = InferenceClient(model="moonshotai/Kimi-K2-Instruct", token=HF_TOKEN)


@app.get("/")
def read_index():
    return FileResponse("app/index.html")


@app.get("/health")
def health_check():
    return {"status": "healthy", "server_id": SERVER_ID}


@app.get("/predict")
def predict(text: str):
    # Check agar token missing hai
    if not HF_TOKEN:
        return {"input": text, "result": "Error: HF_TOKEN is missing in .env!", "server_id": SERVER_ID}

    try:
        # Chat completion API call
        messages = [{"role": "user", "content": text}]
        response = client.chat_completion(messages, max_tokens=150)
        reply = response.choices[0].message.content.strip()
    except Exception as e:
        reply = f"API Error: {str(e)}"

    return {
        "input": text,
        "result": reply,
        "server_id": SERVER_ID,
    }


@app.post("/kill")
def kill_server():
    def _die():
        os.kill(os.getpid(), signal.SIGKILL)

    import threading
    threading.Timer(0.5, _die).start()
    return {"message": f"{SERVER_ID} is shutting down...", "server_id": SERVER_ID}