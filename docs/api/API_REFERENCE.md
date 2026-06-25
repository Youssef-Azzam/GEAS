# API Reference

The public runtime exposes these API groups:

- Advisory proposal evaluation: `POST /v1/proposals/evaluate`
- EV-company 48-step schedule intake: `POST /v1/integrations/ev-company/schedules/evaluate`
- Evaluation audit lookup: `GET /v1/evaluations/{audit_id}/detail`
- Fallback evidence lookup: `POST /v1/fallback/evaluate`
- Fallback jobs: `POST /v1/fallback/jobs`, `GET /v1/fallback/jobs/{job_id}`, `POST /v1/fallback/jobs/{job_id}/cancel`
- EV-side station recommendation: `POST /v1/recommendations`
- Final Twin support API: `/api/pf-surrogate/...`

OpenAPI documentation is served by the FastAPI apps when the services are running. Public examples should use `.env.example` and restored demo artifacts, not private deployment credentials.
