# Memo-Main Single-Service V1

## Start

```bash
python -m uvicorn web_app_multimodal:app --host 0.0.0.0 --port 8000
```

## UI Entrypoints

- User chat page: `GET /`
- Admin page: `GET /admin`

## New APIs

- `POST /api/v1/voice/turn`
  - `multipart/form-data`
  - fields:
    - `session_id` (required)
    - `audio` (optional, audio file)
    - `text` (optional)
    - `ingest_memory` (optional, default `true`)
    - `synthesize_tts` (optional, default `true`)
- `POST /api/v1/tts`
  - JSON: `{"text":"...", "emotion":"calm"}`
- `POST /persona/{session_id}/export`
- `GET /persona/{session_id}/files`
- `GET /persona/{session_id}/file/latest`
- `GET /admin/api/sessions?limit=100`
- `GET /admin/api/sessions/{session_id}/messages?limit=200`
- `GET /admin/api/sessions/{session_id}/persona`
- `GET /admin/api/sessions/{session_id}/persona/files`

## Emotion Tags

- `calm`
- `joy`
- `warm`
- `serious`
- `sad`
- `angry`
- `surprised`
- `neutral`

## Required Env

- `SYSTEM_BASE_URL`
- `SYSTEM_API_KEY`
- `SYSTEM_MODEL`
- `USER_BASE_URL`
- `USER_API_KEY`
- `USER_MODEL`
- `SUPABASE_URL`
- `SUPABASE_SERVICE_ROLE_KEY`
- `OPENAI_API_KEY` (or `EMOTION_API_KEY`)
- `ELEVENLABS_API_KEY`
- `ELEVENLABS_VOICE_ID`

## Optional Env

- `EMOTION_BASE_URL` (default OpenAI)
- `EMOTION_API_KEY` (fallback to `OPENAI_API_KEY`)
- `EMOTION_MODEL` (default `gpt-4o-mini`)
- `ELEVENLABS_MODEL_ID` (default `eleven_flash_v2_5`)

