# Part 1C — Proposed API contract

Base path: `/api`. All JSON responses use UTF-8. UUIDs are opaque. The contract is a proposal; implementation awaits architecture approval.

## Endpoints

| Method/path | Purpose | Result |
| --- | --- | --- |
| `GET /api/health` | Liveness/readiness without secrets | `200` with component availability |
| `POST /api/analyses` | Submit exactly one text or URL input | `202` job envelope |
| `POST /api/analyses/document` | Submit one PDF via multipart form | `202` job envelope |
| `GET /api/analyses/{analysis_id}` | Poll or retrieve a persisted analysis | `200` analysis envelope |

Dashboard/history/settings/source explorer endpoints are intentionally deferred. The first integration should prove one complete analysis lifecycle before expanding the API surface.

## Submission requests

`POST /api/analyses`

```json
{
  "input_type": "text",
  "text": "A claim or article body...",
  "title": "Optional user supplied title"
}
```

```json
{
  "input_type": "url",
  "url": "https://example.org/article"
}
```

Exactly one input mode is accepted. Text must be nonblank and bounded. URL processing is server-side and subject to SSRF controls; `http` and `https` are the only candidate schemes. No client-provided source/score/verdict fields are accepted.

`POST /api/analyses/document` uses `multipart/form-data` with `file` and optional `title`. The initial contract accepts PDF only. The service validates PDF bytes rather than the client MIME type.

Success response (`202`):

```json
{
  "analysis_id": "c0f31c92-8b49-4f2d-9c8a-d1fe4d1503fc",
  "status": "pending",
  "poll_url": "/api/analyses/c0f31c92-8b49-4f2d-9c8a-d1fe4d1503fc",
  "created_at": "2026-12-23T10:15:00Z"
}
```

## Analysis response

While non-terminal, return status and safe progress only:

```json
{
  "analysis_id": "c0f31c92-8b49-4f2d-9c8a-d1fe4d1503fc",
  "status": "running",
  "created_at": "2026-12-23T10:15:00Z",
  "updated_at": "2026-12-23T10:15:04Z",
  "progress": {"stage": "evidence_retrieval", "message": "Retrieving sources", "percent": null},
  "result": null,
  "warnings": []
}
```

Terminal success carries separate tracks and decision fields:

```json
{
  "analysis_id": "c0f31c92-8b49-4f2d-9c8a-d1fe4d1503fc",
  "status": "complete_with_warnings",
  "result": {
    "article_classification": {
      "status": "available",
      "label": "fake_pattern_signal",
      "fake_probability": 0.71,
      "model_name": "logistic_regression",
      "warning": "Content-classification signal only; not factual verification."
    },
    "verification": {
      "status": "available",
      "coverage": {"verifiable_claims": 3, "adequately_evidenced_claims": 2},
      "claims": [
        {
          "claim_id": "clm_01",
          "text": "The checkable factual claim...",
          "kind": "factual",
          "importance": 3,
          "verdict": "contradicted",
          "evidence_ids": ["ev_01"],
          "confidence": 0.84
        }
      ],
      "evidence": [
        {
          "evidence_id": "ev_01",
          "claim_id": "clm_01",
          "stance": "contradicts",
          "relevance": 0.91,
          "excerpt": "Short retrieved passage...",
          "source": {"title": "Source title", "url": "https://example.org", "publisher": "Example", "published_at": "2026-12-01", "retrieved_at": "2026-12-23T10:15:08Z"}
        }
      ]
    },
    "article_assessment": {
      "verdict": "mixed",
      "confidence": 0.62,
      "evidence_strength": "moderate",
      "rationale": "A central claim is contradicted while another is unknown."
    },
    "explanation": {"status": "unavailable", "text": null}
  },
  "warnings": [{"code": "news_api_unavailable", "message": "One evidence provider was unavailable; other sources were searched."}]
}
```

The example illustrates shape only; it is not a real result, source, score or supported model output. `confidence`, `evidence_strength`, relevance, and source metadata are deliberately distinct. Optional modules use `status: unavailable` and `null`, never fabricated numerics.

## Statuses and polling

- `pending`: stored but not claimed by a worker.
- `running`: one worker has claimed the job.
- `complete`: terminal result with no operational warning.
- `complete_with_warnings`: terminal result with one or more degraded components.
- `failed`: terminal processing failure; includes a safe error code.
- `interrupted`: terminal because server shutdown/recovery found an abandoned job.

Poll every 1–2 seconds initially, stopping on any terminal status. Back off after repeated network failures. A `running` response is not a success result. The server must make state transitions conditional so duplicate browser submissions/retries cannot claim the same job twice.

## Error envelope

```json
{
  "error": {
    "code": "invalid_url",
    "message": "The URL is not allowed.",
    "request_id": "req_..."
  }
}
```

Use `422` for schema/field validation, `404` for unknown analysis IDs, `413` for oversized bodies/files, `415` for unsupported upload type, `429` for rate limits, and `500`/`503` for safe unexpected/dependency failures. Never return stack traces, connection strings, provider keys, internal IP addresses or raw parser exceptions. A failed job can expose a user-actionable safe code through `GET /analyses/{id}`.

`GET /api/health` should expose only readiness booleans, for example `{"status":"ok","database":"ready","classical_model":"unavailable"}`. It must not load large models merely to answer liveness.
