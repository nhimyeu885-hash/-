# Digital Human V1 (Standalone)

独立数字人应用（与现有手账项目完全隔离），包含：
- 实时语音输入（OpenAI Realtime + WebRTC）
- 情绪结构化输出（emotion tag）
- 记忆库检索与回写（后端文件型 memory store）
- ElevenLabs 语音合成与前端嘴型动画

## 目录结构

- `server/` 后端 API
- `client/` 前端应用

## 快速启动

### 1) 启动后端

```bash
cd digital-human-v1/server
npm install
cp .env.example .env
npm run dev
```

### 2) 启动前端

```bash
cd digital-human-v1/client
npm install
cp .env.example .env
npm run dev
```

默认：
- 后端 `http://localhost:8787`
- 前端 `http://localhost:5174`

## 必填环境变量

后端 `.env`:
- `OPENAI_API_KEY`
- `ELEVENLABS_API_KEY`
- `ELEVENLABS_VOICE_ID`

前端 `.env`:
- `VITE_API_BASE_URL=http://localhost:8787`

## 说明

- 本版本是 V1 落地骨架，优先保证链路可跑通。
- Realtime 会走 OpenAI 官方 WebRTC 会话流程（后端 mint client secret）。
- 模型输出要求 JSON：`{"response":"...","emotion":"calm"}`，后端按 emotion 映射 ElevenLabs voice settings。

## Autonomous Persona Training (Added)

- Server now supports auto persona training from memory records.
- New endpoints:
  - `POST /api/v1/persona/train` body: `{ "userId": "u001", "force": true }`
  - `GET /api/v1/persona/:userId`
- Realtime session creation (`/api/v1/realtime/client-secret`) now injects persona profile into instructions.
- Training is triggered automatically after memory upsert/upsert-turn with debounce + interval retry.

### New server env vars

- `PERSONA_FILE=./data/persona.json`
- `PERSONA_TRAIN_MODEL=gpt-4o-mini`
- `PERSONA_TRAIN_TEMPERATURE=0.2`
- `PERSONA_TRAIN_MAX_MEMORIES=120`
- `PERSONA_TRAIN_MIN_DELTA=6`
- `PERSONA_AUTO_TRAIN_ENABLED=true`
- `PERSONA_AUTO_TRAIN_INTERVAL_MS=120000`
- `PERSONA_AUTO_TRAIN_DEBOUNCE_MS=6000`

## Memo-Main Integration (Voice + Document Memory)

Digital Human client can call memo-main multimodal endpoints directly.

Client env:
- `VITE_MEMO_API_BASE_URL=http://localhost:8000`

Required memo-main endpoints:
- `POST /tools/transcribe-audio`
- `POST /tools/summarize-document`
- `POST /tools/ingest-transcript`

In client UI (Memory panel), use:
- `Audio to Transcript to Memory`
- `Document to Summary to Memory`

Realtime sync:
- Enable `Auto sync transcript to memo-main` in the top control bar.
- Each completed turn will push transcript into memo-main L0 buffer.
