# Agentic AI-Powered Disaster Assessment and Emergency Response System (Flood Focus)

An offline-capable, edge-friendly multimodal disaster assessment and emergency response planning system combining UAV imagery/telemetry, before/after optical and SAR satellite tiles (compatible with ISRO's Disaster Management Support Programme via `SatelliteSource`), road networks, critical facilities, and response resources.

## Architecture

```text
+-----------------------------------------------------------------------------+
|                    FastAPI API & WCAG 2.2 AA Web Console                    |
|   /health  /api/v1/config  /api/v1/missions/demo  /analyze  /export/{fmt}   |
+--------------------------------------+--------------------------------------+
                                       |
                                       v
+-----------------------------------------------------------------------------+
|                    MissionOrchestrator (agents/orchestrator.py)             |
|                                                                             |
|  1. ImageInterpretationAgent ---> Detector (OpenCV / lazy ONNX) + georef.py |
|  2. DamageAnalysisAgent      ---> Multi-temporal optical + SAR change map   |
|  3. SpatialReasoningAgent    ---> Cached NetworkX graph, safe routes, facs  |
|  4. PriorityAgent            ---> Weighted score w1..w4 + PriorityBreakdown |
|  5. EmergencyResponsePlanner ---> Dispatch teams/boats/ambulances + reasons |
+--------------------------------------+--------------------------------------+
                                       |
          +----------------------------+----------------------------+
          v                            v                            v
+-------------------+      +-----------------------+      +-------------------+
|  Google Services  |      |   Exports (exports.py)|      |   Evaluation      |
|  - Gemini API     |      |   - GeoJSON           |      |   - <= 10 m mean  |
|  - Maps JS API    |      |   - CSV               |      |     georef error  |
|  - GCS / Firestore|      |   - WebVTT Captions   |      |   - Batch timing  |
|  (local fallback) |      |   - Annotated MP4     |      |                   |
+-------------------+      +-----------------------+      +-------------------+
```

## Quick Start (Offline Demo Mode)

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
```

Run tests and georeferencing evaluation:

```bash
ruff check .
ruff format --check .
pytest --cov=src --cov-report=term-missing --cov-fail-under=85
python scripts/evaluate_georef.py
```

Start the API and web UI in offline demo mode:

```bash
# Windows PowerShell
$env:DEMO_MODE="1"
$env:PYTHONPATH="src"
uvicorn disaster_ai.api:app --host 127.0.0.1 --port 8000
```

Then open `http://127.0.0.1:8000/` in your browser.

## Environment Variables

See [`.env.example`](.env.example) for all variables:
- `DEMO_MODE`: `1` (default) uses deterministic synthetic scenes and classical OpenCV fallback.
- `GEMINI_API_KEY`: Optional Google Gemini API key for batched structured agent reasoning.
- `GEMINI_MODEL`: Gemini model identifier (default `gemini-2.5-flash`).
- `MAPS_API_KEY`: Optional browser-side Google Maps JS API key (restrict by HTTP referrer in Google Cloud Console).
- `ONNX_MODEL_PATH`: Optional path to an ONNX object detection model (`requirements-optional.txt`).
- `GCS_BUCKET_NAME`, `FIRESTORE_COLLECTION`: Optional Google Cloud Storage / Firestore persistence.

## API Examples

Health check:
```bash
curl http://127.0.0.1:8000/health
```

Run seeded demo mission:
```bash
curl -X POST http://127.0.0.1:8000/api/v1/missions/demo -H "Content-Type: application/json" -d "{\"seed\": 2026}"
```

Download GeoJSON, CSV, WebVTT, or annotated MP4:
```bash
curl http://127.0.0.1:8000/api/v1/missions/<mission_id>/export/geojson -o detections.geojson
curl http://127.0.0.1:8000/api/v1/missions/<mission_id>/export/csv -o detections.csv
```

## Requirement -> File -> Test Matrix

| Requirement | Implementation File | Verification Test |
| --- | --- | --- |
| 1. Detect people, vehicles, buildings, flooded areas | `src/disaster_ai/detection.py` | `tests/test_detection.py` |
| 2. Before/after damage assessment & ISRO DMSP `SatelliteSource` | `src/disaster_ai/damage.py`, `src/disaster_ai/ingest.py` | `tests/test_damage.py` |
| 3. Vectorized UAV georeferencing + 1-sigma uncertainty <= 10 m | `src/disaster_ai/georef.py`, `src/disaster_ai/evaluation.py` | `tests/test_georef.py`, `tests/test_evaluation.py` |
| 4. Spatial reasoning (facilities, accessibility, safe routes) | `src/disaster_ai/spatial.py` | `tests/test_spatial.py` |
| 5. Multi-agent orchestration (`Image->Damage->Spatial->Priority->Planner`) | `src/disaster_ai/agents/*.py` | `tests/test_agents.py`, `tests/test_pipeline.py` |
| 6. Explainable recommendations & score breakdowns | `src/disaster_ai/agents/priority_agent.py`, `planner_agent.py` | `tests/test_agents.py`, `tests/test_pipeline.py` |
| 7. GeoJSON, CSV, WebVTT, annotated video, accessible map UI | `src/disaster_ai/exports.py`, `web/*` | `tests/test_exports.py`, `tests/test_accessibility.py` |
| Security & Google Services with fallbacks | `src/disaster_ai/api.py`, `google_services.py` | `tests/test_api.py`, `tests/test_google_services.py` |
