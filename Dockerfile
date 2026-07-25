FROM python:3.9-slim 
RUN apt-get update && apt-get install ffmpeg libsm6 libxext6  -y
WORKDIR /app
COPY ./requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt  
COPY . /app


CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]  # Run the app