FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Train inside the image so the model always matches the installed scikit-learn
RUN python train.py

# Cloud Run sets $PORT; gunicorn is the production server (not Flask's dev server)
CMD exec gunicorn --bind :$PORT --workers 1 --threads 4 app:app
