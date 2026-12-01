# Google Cloud Run Deployment Guide

## Prerequisites
- Google Cloud CLI (`gcloud`) authenticated to your GCP project.
- Optional: Gemini API key stored in Secret Manager (`GEMINI_API_KEY`).
- Optional: Browser-restricted `MAPS_API_KEY` (restrict by HTTP referrer to your Cloud Run URL in Google Cloud Console -> APIs & Services -> Credentials).

## Build and Deploy to Cloud Run

```bash
PROJECT_ID="your-gcp-project-id"
REGION="asia-south1"
SERVICE="disaster-ai"

# 1. Build container image using Cloud Build
gcloud builds submit --tag "gcr.io/${PROJECT_ID}/${SERVICE}:latest" .

# 2. Deploy to Cloud Run (non-root container on port 8080)
gcloud run deploy "${SERVICE}" \
  --image "gcr.io/${PROJECT_ID}/${SERVICE}:latest" \
  --region "${REGION}" \
  --platform managed \
  --allow-unauthenticated \
  --memory 1Gi \
  --cpu 1 \
  --set-env-vars "DEMO_MODE=1,APP_ENV=production,CORS_ALLOWED_ORIGINS=[\"https://${SERVICE}-xxxx.a.run.app\"]"
```

To enable Gemini and optional GCS/Firestore persistence:
```bash
gcloud run services update "${SERVICE}" \
  --region "${REGION}" \
  --set-env-vars "GCS_BUCKET_NAME=${PROJECT_ID}-disaster-artifacts,FIRESTORE_COLLECTION=disaster_missions" \
  --set-secrets "GEMINI_API_KEY=gemini-api-key:latest"
```
