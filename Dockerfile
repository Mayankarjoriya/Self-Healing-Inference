# Use a lightweight Python image
FROM python:3.9-slim

# Set the working directory inside the container
WORKDIR /code

# Copy requirements and install dependencies
COPY ./requirements.txt /code/requirements.txt
RUN pip install --no-cache-dir --upgrade -r /code/requirements.txt

# Pre-download the Hugging Face model during the build phase
# This is a hackathon pro-tip: It prevents the container from re-downloading the model on every restart!
RUN python -c "from transformers import pipeline; pipeline('sentiment-analysis', model='distilbert-base-uncased-finetuned-sst-2-english')"

# Copy your application code
COPY ./app /code/app

# Command to run the FastAPI server
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]