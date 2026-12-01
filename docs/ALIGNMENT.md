# Problem Statement Alignment

This document maps each challenge requirement to its concrete implementation and verification tests.

| # | Challenge Capability / Deliverable | Code Modules & Symbols | Proving Tests | Status |
| --- | --- | --- | --- | --- |
| 1 | Detect people, vehicles, buildings, and flooded areas (edge CPU + optional ONNX) | `src/disaster_ai/detection.py` (`Detector`, `OpenCVFallbackDetector`, `OnnxDetector`, `stream_video_frames`) | `tests/test_detection.py` | Done |
| 2 | Multi-temporal before/after damage assessment + ISRO DMSP `SatelliteSource` plugin interface | `src/disaster_ai/damage.py` (`assess_multitemporal_damage`, `compute_change_map`, `grade_damage_index`), `src/disaster_ai/ingest.py` (`SatelliteSource`) | `tests/test_damage.py` | Done |
| 3 | Georeference detections from UAV GNSS, camera intrinsics, gimbal/platform orientation + <= 10 m accuracy | `src/disaster_ai/georef.py` (`georeference_pixels`), `src/disaster_ai/evaluation.py` (`evaluate_georef_accuracy`) | `tests/test_georef.py`, `tests/test_evaluation.py`, `scripts/evaluate_georef.py` | Done |
| 4 | Spatial reasoning: nearby critical facilities, road accessibility, safe routes, population at risk | `src/disaster_ai/spatial.py` (`find_safe_route`, `compute_zone_accessibility`, `nearest_operational_facility`), `src/disaster_ai/agents/spatial_agent.py` | `tests/test_spatial.py`, `tests/test_pipeline.py` | Done |
| 5 | Agentic AI: 5 specialized agents coordinated by `MissionOrchestrator` | `src/disaster_ai/agents/` (`ImageInterpretationAgent`, `DamageAnalysisAgent`, `SpatialReasoningAgent`, `PriorityAgent`, `EmergencyResponsePlannerAgent`, `MissionOrchestrator`) | `tests/test_agents.py`, `tests/test_pipeline.py` | Done |
| 6 | Explainable recommendations (teams, boats, ambulances, supplies, dry routes, reasons, priority breakdown) | `src/disaster_ai/agents/priority_agent.py` (`compute_priority_breakdown`), `src/disaster_ai/agents/planner_agent.py` | `tests/test_agents.py`, `tests/test_pipeline.py` | Done |
| 7 | Outputs: annotated MP4 video, map-based UI + accessible tables, GeoJSON, CSV, WebVTT | `src/disaster_ai/exports.py`, `web/index.html`, `web/app.js`, `src/disaster_ai/api.py` | `tests/test_exports.py`, `tests/test_api.py`, `tests/test_accessibility.py` | Done |
| 8 | Google Services: Gemini API (`google-genai`), Maps JS API config, Cloud Run `Dockerfile`, optional GCS/Firestore adapters | `src/disaster_ai/google_services.py`, `src/disaster_ai/agents/llm.py`, `Dockerfile`, `docs/DEPLOY.md` | `tests/test_google_services.py`, `tests/test_agents.py` | Done |
| 9 | Honest note on real-world satellite/ONNX assets | Synthetic scenes & OpenCV fallback are bundled for offline execution; real ISRO DMSP GeoTIFF ingestion and custom ONNX weights plug into `SatelliteSource` and `ONNX_MODEL_PATH` | `tests/test_detection.py` | Partial (synthetic/fallback bundled; live weights/credentials optional) |
