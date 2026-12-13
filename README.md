# Breast cancer prediction demo (educational only)

Run locally:
    python3 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    python train.py
    python app.py          -> http://localhost:8080

Deploy to Cloud Run:
    gcloud run deploy cancer-api --source . --region europe-west1 --memory 512Mi --allow-unauthenticated

Deploy to App Engine (instead of Cloud Run):
    python train.py     # run in the same environment you will pin below
    pip freeze | grep -i scikit-learn    # copy the version into requirements.txt as scikit-learn==X.Y.Z
    gcloud app create --region=europe-west
    gcloud app deploy
