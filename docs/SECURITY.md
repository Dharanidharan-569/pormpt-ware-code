# Threat Model & Security Controls

## Assets & Trust Boundaries
- **Secrets**: `GEMINI_API_KEY`, `MAPS_API_KEY` loaded solely from environment via `pydantic-settings` (`SecretStr`).
- **Untrusted Inputs**: Uploaded UAV images/videos, GNSS/pose form parameters, mission IDs, and LLM responses/telemetry text.

## Mitigations Mapped to Code

| Threat | Mitigation | Implementation | Verification |
| --- | --- | --- | --- |
| Secret leakage in logs or config | `SecretStr` in `Settings`; `SecretRedactingFilter` strips keys/tokens; `.env` gitignored | `src/disaster_ai/config.py`, `src/disaster_ai/logging_setup.py`, `.gitignore` | `tests/test_api.py` |
| Unbounded Maps key abuse | Documented HTTP-referrer restriction for `MAPS_API_KEY` | `src/disaster_ai/google_services.py` (`build_maps_client_config`), `docs/DEPLOY.md` | `tests/test_google_services.py` |
| Malicious file upload (spoofed ext, wrong MIME, oversized, zip/image bomb) | Size cap, extension allowlist, MIME check, magic-byte verification, UUID filename, OpenCV decode bounds, `finally` temp cleanup | `src/disaster_ai/ingest.py` (`validate_upload_bytes`, `save_validated_upload`, `cleanup_temp_dir`) | `tests/test_api.py` |
| Path traversal | `validate_safe_path` resolves target and verifies `.relative_to(base_dir)` | `src/disaster_ai/ingest.py`, `src/disaster_ai/api.py` | `tests/test_api.py` |
| NaN / Inf / out-of-range telemetry | `FiniteFloat` validator + `allow_inf_nan=False` + range constraints on `UavPose`, `CameraIntrinsics` | `src/disaster_ai/models.py` | `tests/test_api.py`, `tests/test_georef.py` |
| Prompt injection & arbitrary LLM output | Telemetry fenced in `<<<UNTRUSTED_DATA>>>` delimiters; strict Pydantic JSON schema validation; zero `eval`/`exec`; deterministic fallback | `src/disaster_ai/agents/llm.py` (`build_delimited_prompt`, `LlmAdvisor`) | `tests/test_agents.py` |
| XSS / Clickjacking / MIME sniffing | CSP without `'unsafe-inline'`, `X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff`, `Referrer-Policy`; frontend uses `textContent` only | `src/disaster_ai/api.py` (`SecurityHeadersMiddleware`), `web/app.js` | `tests/test_api.py` |
| Abuse / DoS | Sliding-window per-IP rate limiter (`RATE_LIMIT_REQUESTS_PER_MIN`) and bounded video frames | `src/disaster_ai/api.py` (`SlidingWindowRateLimiter`) | `tests/test_api.py` |
| Container privilege escalation | Slim Python image running as non-root `appuser` with `/health` `HEALTHCHECK` | `Dockerfile` | Container build inspection |
