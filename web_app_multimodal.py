"""
MemOS Web API - Multimodal Version with File Upload Support
支持图片、PDF、文档上传和转录
"""

import os
import uuid
import asyncio
import base64
import requests
import secrets
from datetime import datetime
from contextlib import asynccontextmanager
from typing import List, Optional, Dict, Any
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, UploadFile, File, Form
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from dotenv import load_dotenv

from graph import chat, get_graph
from perception import (
    process_attachment,
    transcribe_audio_payload,
    summarize_document_payload,
)
from supabase import create_client
from emotion_analyzer import analyze_emotion, normalize_emotion, EMOTION_TAGS
from persona_exporter import (
    export_persona_snapshot,
    list_persona_files,
    load_latest_persona_file,
)

load_dotenv()

_ENV_PLACEHOLDER_PATTERNS = (
    "your_",
    "your-",
    "changeme",
    "replace_me",
    "your-project.supabase.co",
)


def _is_env_value_usable(value: Optional[str]) -> bool:
    """Return True when env value exists and is not a template placeholder."""
    if not value:
        return False
    raw = value.strip()
    if not raw:
        return False
    lower = raw.lower()
    return not any(token in lower for token in _ENV_PLACEHOLDER_PATTERNS)

# 创建上传目录
def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


ADMIN_REQUIRE_AUTH = _env_bool("ADMIN_REQUIRE_AUTH", True)
ADMIN_API_TOKEN = (os.getenv("ADMIN_API_TOKEN", "") or "").strip()
SHOW_INTERNAL_ERROR_DETAIL = _env_bool("DEBUG_ERROR_DETAIL", False)


def _get_max_upload_bytes(default: int = 15 * 1024 * 1024) -> int:
    raw = (os.getenv("MAX_UPLOAD_BYTES", "") or "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
        return value if value > 0 else default
    except Exception:
        return default


UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)
MAX_UPLOAD_BYTES = _get_max_upload_bytes()

# ============================================================================
# Pydantic Models
# ============================================================================

class ChatRequest(BaseModel):
    """Chat request model"""
    message: str = Field(default="", description="User message", min_length=0)
    session_id: str = Field(default="default", description="Unique session ID")
    attachments: Optional[List[dict]] = Field(default=None, description="Attachments")


class ChatResponse(BaseModel):
    """Chat response model"""
    response: str = Field(..., description="AI response")
    intent: str = Field(..., description="Detected intent (CHAT/WORK)")
    metadata: dict = Field(..., description="Response metadata")
    attachments_processed: List[dict] = Field(default=[], description="Processed attachments")


class StatsResponse(BaseModel):
    """System stats response"""
    l0_total: int
    l0_processed: int
    l0_unprocessed: int
    l3_entities: int
    atomic_facts: int
    compiled_entities: int


class PersonaTrainRequest(BaseModel):
    user_id: str = Field(default="", description="Canonical user ID")
    session_id: str = Field(default="", description="Legacy session ID (compatible)")
    force: bool = Field(default=False, description="Force training even if delta is small")
    persona_keys: Optional[List[str]] = Field(default=None, description="Persona keys to train")


class IngestTranscriptRequest(BaseModel):
    """Realtime transcript ingest request."""
    user_id: str = Field(default="", description="Canonical user ID")
    session_id: str = Field(default="", description="Legacy session ID")
    user_text: str = Field(..., min_length=1, description="User transcript text")
    assistant_text: str = Field(default="", description="Assistant response text (optional)")
    emotion: str = Field(default="", description="Detected emotion tag (optional)")
    source: str = Field(default="digital-human-v1", description="Source system name")


class PersonaRejectRequest(BaseModel):
    reason: str = Field(default="rejected by admin", description="Reject reason")


class PersonaExternalRefreshRequest(BaseModel):
    force: bool = Field(default=False, description="Force refresh")


class TTSRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Text to synthesize")
    emotion: str = Field(default="calm", description="Emotion tag")


# ============================================================================
# FastAPI App
# ============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown events"""
    print("=" * 60)
    print("MemOS Multimodal Web API Starting...")
    print("=" * 60)
    print(f"Upload directory: {UPLOAD_DIR.absolute()}")

    # Pre-load graph only when Supabase config is ready.
    supabase_url_ready = _is_env_value_usable(os.getenv("SUPABASE_URL"))
    supabase_key_ready = _is_env_value_usable(os.getenv("SUPABASE_SERVICE_ROLE_KEY"))
    if supabase_url_ready and supabase_key_ready:
        try:
            get_graph()
            print("[OK] Graph initialized")
        except Exception as e:
            print(f"[WARN] Graph preload skipped: {e}")
    else:
        print("[WARN] Graph preload skipped (missing SUPABASE_URL/SUPABASE_SERVICE_ROLE_KEY)")
    print("[OK] Multimodal support enabled (Images, PDF, Audio)")

    yield

    print("Shutting down...")


app = FastAPI(
    title="MemOS Multimodal API",
    description="AI Memory System with RAG pipeline and Multimodal Support",
    version="2.1.0",
    lifespan=lifespan
)

# Add CORS middleware
_cors_env = os.getenv("CORS_ALLOW_ORIGINS", "*").strip()
_cors_origins = [origin.strip() for origin in _cors_env.split(",") if origin.strip()] or ["*"]
_cors_allow_credentials = "*" not in _cors_origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=_cors_allow_credentials,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount uploads directory for serving files
app.mount("/uploads", StaticFiles(directory="uploads"), name="uploads")


@app.exception_handler(HTTPException)
async def _http_exception_handler(_: Request, exc: HTTPException):
    detail = exc.detail
    if exc.status_code == 500 and not SHOW_INTERNAL_ERROR_DETAIL:
        detail = "Internal server error."
    return JSONResponse(status_code=exc.status_code, content={"detail": detail})


@app.exception_handler(Exception)
async def _unhandled_exception_handler(_: Request, exc: Exception):
    detail = str(exc) if SHOW_INTERNAL_ERROR_DETAIL else "Internal server error."
    return JSONResponse(status_code=500, content={"detail": detail})


# ============================================================================
# Helper Functions
# ============================================================================

def get_mime_type(filename: str) -> str:
    """Get MIME type from filename"""
    ext = Path(filename).suffix.lower()
    mime_types = {
        '.jpg': 'image/jpeg',
        '.jpeg': 'image/jpeg',
        '.png': 'image/png',
        '.gif': 'image/gif',
        '.webp': 'image/webp',
        '.pdf': 'application/pdf',
        '.doc': 'application/msword',
        '.docx': 'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
        '.txt': 'text/plain',
        '.mp3': 'audio/mpeg',
        '.mp4': 'video/mp4',
        '.wav': 'audio/wav',
    }
    return mime_types.get(ext, 'application/octet-stream')


def save_upload_file(file: UploadFile) -> dict:
    """Persist uploaded file and return normalized metadata."""
    file_id = str(uuid.uuid4())[:8]
    ext = Path(file.filename or "").suffix
    new_filename = f"{file_id}{ext}"
    file_path = UPLOAD_DIR / new_filename

    bytes_written = 0
    chunk_size = 1024 * 1024
    with open(file_path, "wb") as f:
        while True:
            chunk = file.file.read(chunk_size)
            if not chunk:
                break
            bytes_written += len(chunk)
            if bytes_written > MAX_UPLOAD_BYTES:
                f.close()
                file_path.unlink(missing_ok=True)
                raise HTTPException(
                    status_code=413,
                    detail=f"Uploaded file is too large. Max allowed is {MAX_UPLOAD_BYTES} bytes.",
                )
            f.write(chunk)

    mime_type = file.content_type or get_mime_type(file.filename or "")
    return {
        "absolute_path": str(file_path.absolute()),
        "relative_url": f"/uploads/{new_filename}",
        "saved_as": new_filename,
        "mime_type": mime_type,
        "original_name": file.filename or new_filename,
    }


def _is_supabase_ready() -> bool:
    return _is_env_value_usable(os.getenv("SUPABASE_URL")) and _is_env_value_usable(
        os.getenv("SUPABASE_SERVICE_ROLE_KEY")
    )


def _get_supabase_client():
    if not _is_supabase_ready():
        raise RuntimeError("Supabase is not configured (SUPABASE_URL / SUPABASE_SERVICE_ROLE_KEY).")
    return create_client(
        os.getenv("SUPABASE_URL"),
        os.getenv("SUPABASE_SERVICE_ROLE_KEY"),
    )


def _tts_voice_settings(emotion: str) -> Dict[str, Any]:
    tag = normalize_emotion(emotion)
    if tag == "joy":
        return {"stability": 0.42, "similarity_boost": 0.78, "style": 0.45, "use_speaker_boost": True}
    if tag == "warm":
        return {"stability": 0.50, "similarity_boost": 0.80, "style": 0.38, "use_speaker_boost": True}
    if tag == "serious":
        return {"stability": 0.68, "similarity_boost": 0.75, "style": 0.20, "use_speaker_boost": True}
    if tag == "sad":
        return {"stability": 0.62, "similarity_boost": 0.74, "style": 0.15, "use_speaker_boost": True}
    if tag == "angry":
        return {"stability": 0.70, "similarity_boost": 0.72, "style": 0.35, "use_speaker_boost": True}
    if tag == "surprised":
        return {"stability": 0.45, "similarity_boost": 0.76, "style": 0.48, "use_speaker_boost": True}
    if tag == "neutral":
        return {"stability": 0.58, "similarity_boost": 0.74, "style": 0.22, "use_speaker_boost": True}
    return {"stability": 0.60, "similarity_boost": 0.78, "style": 0.18, "use_speaker_boost": True}


def _synthesize_tts_payload(text: str, emotion: str = "calm") -> Dict[str, Any]:
    payload_text = (text or "").strip()
    if not payload_text:
        return {"ok": False, "error": "Text is empty.", "mime_type": "", "audio_base64": ""}

    api_key = os.getenv("ELEVENLABS_API_KEY", "").strip()
    voice_id = os.getenv("ELEVENLABS_VOICE_ID", "").strip()
    model_id = os.getenv("ELEVENLABS_MODEL_ID", "eleven_flash_v2_5").strip()
    if not api_key or not voice_id:
        return {
            "ok": False,
            "error": "ElevenLabs is not configured (ELEVENLABS_API_KEY / ELEVENLABS_VOICE_ID).",
            "mime_type": "",
            "audio_base64": "",
        }

    endpoint = (
        f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}/stream"
        "?output_format=mp3_44100_128"
    )
    try:
        response = requests.post(
            endpoint,
            headers={
                "xi-api-key": api_key,
                "Content-Type": "application/json",
            },
            json={
                "text": payload_text,
                "model_id": model_id,
                "voice_settings": _tts_voice_settings(emotion),
            },
            timeout=60,
        )
        if not response.ok:
            return {
                "ok": False,
                "error": f"ElevenLabs TTS failed: {response.status_code} {response.text[:300]}",
                "mime_type": "",
                "audio_base64": "",
            }
        return {
            "ok": True,
            "error": "",
            "mime_type": "audio/mpeg",
            "audio_base64": base64.b64encode(response.content).decode("utf-8"),
        }
    except Exception as e:
        return {"ok": False, "error": str(e), "mime_type": "", "audio_base64": ""}


def _insert_transcript_rows(
    user_id: str,
    session_id: str,
    user_text: str,
    assistant_text: str = "",
    emotion: str = "",
    source: str = "digital-human-v1",
    extra_meta: Optional[Dict[str, Any]] = None,
) -> List[str]:
    content = (user_text or "").strip()
    if not content:
        raise ValueError("user_text is empty")

    client = _get_supabase_client()
    now = datetime.utcnow().isoformat()
    base_meta: Dict[str, Any] = {
        "source": source,
        "user_id": user_id,
        "session_id": session_id or user_id,
        "modality": "voice_realtime",
        "emotion": normalize_emotion(emotion),
        "ingested_at": now,
    }
    if extra_meta:
        base_meta.update(extra_meta)

    user_row = {
        "role": "user",
        "content": content,
        "meta_data": base_meta,
        "processed": False,
    }
    client.table("mem_l0_buffer").insert(user_row).execute()

    inserted_roles = ["user"]
    ai_content = (assistant_text or "").strip()
    if ai_content:
        ai_row = {
            "role": "ai",
            "content": ai_content,
            "meta_data": {
                **base_meta,
                "source": f"{source}-assistant",
            },
            "processed": False,
        }
        client.table("mem_l0_buffer").insert(ai_row).execute()
        inserted_roles.append("ai")
    return inserted_roles


def _extract_session_id(meta_data: Any) -> str:
    if isinstance(meta_data, dict):
        value = str(meta_data.get("session_id", "")).strip()
        if value:
            return value
    return "default"


def _query_session_messages(session_id: str, limit: int = 200) -> List[Dict[str, Any]]:
    client = _get_supabase_client()
    cap = max(1, min(limit, 1000))

    result = (
        client.table("mem_l0_buffer")
        .select("id, role, content, meta_data, processed, created_at")
        .contains("meta_data", {"session_id": session_id})
        .order("created_at", desc=False)
        .limit(cap)
        .execute()
    )
    rows = result.data or []
    if rows:
        return rows

    # Fallback for rows that may not be indexed in query planner yet.
    fallback_scan = max(cap * 20, 1000)
    fallback = (
        client.table("mem_l0_buffer")
        .select("id, role, content, meta_data, processed, created_at")
        .order("created_at", desc=True)
        .limit(fallback_scan)
        .execute()
    )
    filtered = [
        row
        for row in (fallback.data or [])
        if _extract_session_id(row.get("meta_data")) == session_id
    ]
    filtered.sort(key=lambda x: x.get("created_at", ""))
    return filtered[-cap:]


def _safe_preview(text: str, max_len: int = 120) -> str:
    clean = (text or "").replace("\n", " ").strip()
    if len(clean) <= max_len:
        return clean
    return f"{clean[:max_len]}..."


def _resolve_canonical_user_id(user_id: str = "", session_id: str = "", default: str = "default") -> str:
    clean_user = (user_id or "").strip()
    clean_session = (session_id or "").strip()
    if clean_user and clean_session and clean_user != clean_session:
        raise ValueError("user_id and session_id are both present but not equal")
    return clean_user or clean_session or default


def _get_admin_token(request: Request) -> str:
    header_token = (request.headers.get("X-Admin-Token") or "").strip()
    if header_token:
        return header_token
    query_token = (request.query_params.get("token") or "").strip()
    if query_token:
        return query_token
    cookie_token = (request.cookies.get("admin_token") or "").strip()
    return cookie_token


def _require_admin_access(request: Request) -> None:
    if not ADMIN_REQUIRE_AUTH:
        return
    if not ADMIN_API_TOKEN:
        raise HTTPException(
            status_code=503,
            detail="Admin auth is enabled but ADMIN_API_TOKEN is not configured.",
        )
    token = _get_admin_token(request)
    if not token:
        raise HTTPException(status_code=401, detail="Admin token required.")
    if not secrets.compare_digest(token, ADMIN_API_TOKEN):
        raise HTTPException(status_code=403, detail="Invalid admin token.")


# ============================================================================
# API Endpoints
# ============================================================================

@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    """Text-only chat endpoint"""
    try:
        result = await chat(
            user_input=request.message,
            session_id=request.session_id,
            attachments=request.attachments
        )

        return ChatResponse(
            response=result["response"],
            intent=result["intent"],
            metadata=result["metadata"],
            attachments_processed=[]
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/chat/with-files")
async def chat_with_files(
    message: str = Form(default=""),
    session_id: str = Form(default="default"),
    files: List[UploadFile] = File(default=[])
):
    """
    Chat with file upload support

    Supports:
    - Images (jpg, png, gif, webp)
    - Documents (pdf, doc, docx, txt)
    - Audio (mp3, wav) - with transcription + memory summary
    """
    try:
        attachments = []
        processed_attachments = []

        # Process uploaded files
        for file in files:
            if not file.filename:
                continue
            saved = save_upload_file(file)

            attachments.append({
                "url": saved["absolute_path"],
                "mime_type": saved["mime_type"],
                "original_name": saved["original_name"],
            })

            processed_attachments.append({
                "filename": saved["original_name"],
                "mime_type": saved["mime_type"],
                "saved_as": saved["saved_as"],
                "url": saved["relative_url"],
            })

        # Call chat with attachments
        result = await chat(
            user_input=message or "I've uploaded some files for you to analyze.",
            session_id=session_id,
            attachments=attachments if attachments else None
        )

        return ChatResponse(
            response=result["response"],
            intent=result["intent"],
            metadata=result["metadata"],
            attachments_processed=processed_attachments
        )

    except HTTPException:
        raise
    except Exception as e:
        import traceback
        print(f"Error: {e}")
        print(traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/persona/train")
async def train_persona_endpoint(request: PersonaTrainRequest):
    """
    Manually trigger persona training.
    Compatible with both user_id and session_id.
    """
    try:
        canonical_user_id = _resolve_canonical_user_id(request.user_id, request.session_id)
        graph = get_graph()
        result = await graph.train_persona(
            user_id=canonical_user_id,
            force=request.force,
            persona_keys=request.persona_keys,
            reason="manual-force" if request.force else "manual",
        )
        result["user_id"] = canonical_user_id
        return result
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/persona/presets")
async def persona_presets_endpoint():
    try:
        graph = get_graph()
        return graph.get_persona_presets()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/persona/review/queue")
async def persona_review_queue_endpoint(
    request: Request,
    user_id: str = "",
    persona_key: str = "",
    limit: int = 100,
):
    try:
        graph = get_graph()
        if not graph.persona_trainer.validate_admin_token(_get_admin_token(request)):
            raise HTTPException(status_code=401, detail="invalid admin token")
        return await graph.get_persona_review_queue(user_id=user_id, persona_key=persona_key, limit=limit)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/persona/review/{profile_id}/approve")
async def persona_review_approve_endpoint(profile_id: str, request: Request):
    try:
        graph = get_graph()
        if not graph.persona_trainer.validate_admin_token(_get_admin_token(request)):
            raise HTTPException(status_code=401, detail="invalid admin token")
        reviewer = request.headers.get("X-Reviewer", "admin")
        return await graph.approve_persona(profile_id=profile_id, reviewer=reviewer)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/persona/review/{profile_id}/reject")
async def persona_review_reject_endpoint(profile_id: str, payload: PersonaRejectRequest, request: Request):
    try:
        graph = get_graph()
        if not graph.persona_trainer.validate_admin_token(_get_admin_token(request)):
            raise HTTPException(status_code=401, detail="invalid admin token")
        reviewer = request.headers.get("X-Reviewer", "admin")
        return await graph.reject_persona(profile_id=profile_id, reviewer=reviewer, reason=payload.reason)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/persona/external/refresh")
async def persona_external_refresh_endpoint(payload: PersonaExternalRefreshRequest, request: Request):
    try:
        graph = get_graph()
        if not graph.persona_trainer.validate_admin_token(_get_admin_token(request)):
            raise HTTPException(status_code=401, detail="invalid admin token")
        return await graph.refresh_persona_external(force=payload.force)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/persona/{user_id}")
async def get_persona_endpoint(user_id: str, persona_key: str = "analyst", status: str = "active"):
    """
    Read current persona profile for a user.
    """
    try:
        graph = get_graph()
        result = await graph.get_persona_profile(user_id=user_id, persona_key=persona_key, status=status)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/persona/{user_id}/export")
async def export_persona_endpoint(user_id: str, persona_key: str = "analyst", status: str = "active"):
    """
    Export current persona profile into user-scoped files.
    """
    try:
        graph = get_graph()
        profile_data = await graph.get_persona_profile(user_id=user_id, persona_key=persona_key, status=status)
        if not profile_data.get("ok", False):
            raise HTTPException(status_code=404, detail="Persona profile not available.")
        exported = export_persona_snapshot(user_id, profile_data)
        return {
            "ok": True,
            "user_id": user_id,
            "exported": exported,
            "persona": profile_data.get("profile", {}),
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/persona/{user_id}/files")
async def list_persona_files_endpoint(user_id: str):
    """
    List exported persona files for a user.
    """
    try:
        files = list_persona_files(user_id)
        return {"ok": True, "user_id": user_id, "files": files}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/persona/{user_id}/file/latest")
async def latest_persona_file_endpoint(user_id: str):
    """
    Read latest persona export file for a user.
    """
    data = load_latest_persona_file(user_id)
    if not data:
        raise HTTPException(status_code=404, detail="latest persona file not found")
    if not data.get("ok", False):
        raise HTTPException(status_code=500, detail=data.get("error", "failed to load latest persona"))
    return data


@app.post("/tools/transcribe-audio")
async def transcribe_audio(
    file: UploadFile = File(...),
    session_id: str = Form(default="default"),
    ingest_memory: bool = Form(default=True),
):
    """
    Standalone audio transcription + memory summary endpoint.
    Suitable for digital-human voice pipeline.
    """
    try:
        if not file.filename:
            raise HTTPException(status_code=400, detail="No audio file uploaded.")

        saved = save_upload_file(file)
        if not saved["mime_type"].startswith("audio/"):
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported audio type: {saved['mime_type']}",
            )

        payload = await asyncio.to_thread(transcribe_audio_payload, saved["absolute_path"])
        if not payload["ok"]:
            raise HTTPException(status_code=422, detail=payload["error"])

        memory_ingested = False
        memory_error = ""
        if ingest_memory:
            try:
                await chat(
                    user_input=(
                        "请将以下语音信息写入长期记忆，后续对话可以引用。\n\n"
                        f"{payload['summary']}\n\n"
                        f"原始转写：\n{payload['transcript']}"
                    ),
                    session_id=session_id,
                )
                memory_ingested = True
            except Exception as e:
                memory_error = str(e)

        return {
            "ok": True,
            "session_id": session_id,
            "file": {
                "filename": saved["original_name"],
                "mime_type": saved["mime_type"],
                "url": saved["relative_url"],
            },
            "transcript": payload["transcript"],
            "summary": payload["summary"],
            "memory_ingested": memory_ingested,
            "memory_error": memory_error,
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/tools/summarize-document")
async def summarize_document(
    file: UploadFile = File(...),
    session_id: str = Form(default="default"),
    ingest_memory: bool = Form(default=True),
):
    """
    Standalone document extraction + summarization endpoint.
    Suitable for digital-human knowledge ingestion.
    """
    try:
        if not file.filename:
            raise HTTPException(status_code=400, detail="No document file uploaded.")

        saved = save_upload_file(file)
        mime_type = saved["mime_type"]
        allowed_doc = (
            mime_type == "application/pdf"
            or mime_type in (
                "application/msword",
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
            or mime_type.startswith("text/")
        )
        if not allowed_doc:
            raise HTTPException(status_code=400, detail=f"Unsupported document type: {mime_type}")

        payload = await asyncio.to_thread(summarize_document_payload, saved["absolute_path"], mime_type)
        if not payload["ok"]:
            raise HTTPException(status_code=422, detail=payload["error"])

        memory_ingested = False
        memory_error = ""
        if ingest_memory:
            try:
                await chat(
                    user_input=(
                        "请将以下文档摘要写入长期记忆，后续问答优先参考。\n\n"
                        f"{payload['summary']}"
                    ),
                    session_id=session_id,
                )
                memory_ingested = True
            except Exception as e:
                memory_error = str(e)

        return {
            "ok": True,
            "session_id": session_id,
            "file": {
                "filename": saved["original_name"],
                "mime_type": mime_type,
                "url": saved["relative_url"],
            },
            "summary": payload["summary"],
            "raw_text_preview": payload["raw_text"][:3000],
            "memory_ingested": memory_ingested,
            "memory_error": memory_error,
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/tools/ingest-transcript")
async def ingest_transcript(request: IngestTranscriptRequest):
    """
    Ingest realtime voice transcript directly into L0 memory buffer.
    This endpoint is intended for digital-human realtime turn sync.
    """
    try:
        canonical_user_id = _resolve_canonical_user_id(request.user_id, request.session_id)
        canonical_session_id = (request.session_id or canonical_user_id).strip()
        inserted_roles = _insert_transcript_rows(
            user_id=canonical_user_id,
            session_id=canonical_session_id,
            user_text=request.user_text,
            assistant_text=request.assistant_text,
            emotion=request.emotion,
            source=request.source,
        )

        schedule_warning = ""
        try:
            graph = get_graph()
            await graph.mark_persona_dirty(user_id=canonical_user_id)
            await graph.persona_trainer.schedule_debounced_train(
                user_id=canonical_user_id,
                reason="ingest-transcript",
            )
        except Exception as schedule_error:
            schedule_warning = str(schedule_error)

        return {
            "ok": True,
            "inserted_roles": inserted_roles,
            "user_id": canonical_user_id,
            "session_id": canonical_session_id,
            "source": request.source,
            "persona_schedule_warning": schedule_warning,
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/v1/tts")
async def tts_endpoint(request: TTSRequest):
    """
    Synthesize speech from text for frontend replay.
    """
    payload = await asyncio.to_thread(_synthesize_tts_payload, request.text, request.emotion)
    if not payload["ok"]:
        raise HTTPException(status_code=503, detail=payload["error"])
    return {
        "ok": True,
        "emotion": normalize_emotion(request.emotion),
        "mime_type": payload["mime_type"],
        "audio_base64": payload["audio_base64"],
    }


@app.post("/api/v1/voice/turn")
async def voice_turn(
    session_id: str = Form(...),
    audio: Optional[UploadFile] = File(default=None),
    text: str = Form(default=""),
    ingest_memory: bool = Form(default=True),
    synthesize_tts: bool = Form(default=True),
):
    """
    Unified voice turn endpoint:
    audio/text input -> emotion detect -> chat -> emotion detect -> optional memory ingest -> optional TTS.
    """
    clean_session = (session_id or "").strip()
    if not clean_session:
        raise HTTPException(status_code=400, detail="session_id is required.")

    input_mode = "audio" if audio and audio.filename else "text"
    transcript = ""
    audio_summary = ""
    uploaded_file = None

    try:
        if input_mode == "audio":
            saved = save_upload_file(audio)
            uploaded_file = {
                "filename": saved["original_name"],
                "mime_type": saved["mime_type"],
                "url": saved["relative_url"],
            }
            if not saved["mime_type"].startswith("audio/"):
                raise HTTPException(status_code=400, detail=f"Unsupported audio type: {saved['mime_type']}")

            transcribe_payload = await asyncio.to_thread(transcribe_audio_payload, saved["absolute_path"])
            if not transcribe_payload["ok"]:
                raise HTTPException(status_code=422, detail=transcribe_payload["error"])
            transcript = (transcribe_payload.get("transcript") or "").strip()
            audio_summary = (transcribe_payload.get("summary") or "").strip()
        else:
            transcript = (text or "").strip()

        if not transcript:
            raise HTTPException(status_code=400, detail="No usable audio/text input was provided.")

        user_emotion_result = await asyncio.to_thread(analyze_emotion, transcript)
        user_emotion = normalize_emotion(user_emotion_result.get("emotion", "calm"))

        chat_result = await chat(user_input=transcript, session_id=clean_session)
        assistant_response = str(chat_result.get("response", "")).strip()
        assistant_intent = str(chat_result.get("intent", "CASUAL"))
        if not assistant_response:
            raise HTTPException(status_code=500, detail="Assistant returned empty response.")

        assistant_emotion_result = await asyncio.to_thread(analyze_emotion, assistant_response)
        assistant_emotion = normalize_emotion(assistant_emotion_result.get("emotion", "calm"))

        memory_ingested = False
        memory_error = ""
        if ingest_memory:
            try:
                await asyncio.to_thread(
                    _insert_transcript_rows,
                    user_id=clean_session,
                    session_id=clean_session,
                    user_text=transcript,
                    assistant_text=assistant_response,
                    emotion=assistant_emotion,
                    source="voice-turn-v1",
                    extra_meta={
                        "source": "voice-turn-v1",
                        "modality": input_mode,
                        "user_emotion": user_emotion,
                        "assistant_emotion": assistant_emotion,
                    },
                )
                memory_ingested = True
            except Exception as e:
                memory_error = str(e)

        tts_result = {
            "enabled": False,
            "mime_type": "",
            "audio_base64": "",
            "error": "",
        }
        if synthesize_tts:
            tts_payload = await asyncio.to_thread(
                _synthesize_tts_payload,
                assistant_response,
                assistant_emotion,
            )
            if tts_payload["ok"]:
                tts_result["enabled"] = True
                tts_result["mime_type"] = tts_payload["mime_type"]
                tts_result["audio_base64"] = tts_payload["audio_base64"]
            else:
                tts_result["error"] = tts_payload["error"]

        return {
            "ok": True,
            "session_id": clean_session,
            "input": {
                "mode": input_mode,
                "transcript": transcript,
                "audio_summary": audio_summary,
                "file": uploaded_file,
            },
            "assistant": {
                "response": assistant_response,
                "intent": assistant_intent,
                "emotion": assistant_emotion,
            },
            "memory": {
                "ingested": memory_ingested,
                "error": memory_error,
            },
            "tts": tts_result,
            "emotion": {
                "user": user_emotion,
                "assistant": assistant_emotion,
                "allowed_tags": list(EMOTION_TAGS),
            },
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/admin/api/sessions")
async def admin_list_sessions(request: Request, limit: int = 100):
    """
    List sessions inferred from mem_l0_buffer.meta_data.session_id.
    """
    try:
        _require_admin_access(request)
        cap = max(1, min(limit, 300))
        if not _is_supabase_ready():
            return {
                "ok": True,
                "sessions": [],
                "warning": "Supabase is not configured. Set SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY.",
            }
        scan_limit = max(cap * 30, 3000)
        client = _get_supabase_client()
        rows = (
            client.table("mem_l0_buffer")
            .select("id, role, content, meta_data, created_at")
            .order("created_at", desc=True)
            .limit(scan_limit)
            .execute()
        ).data or []

        grouped: Dict[str, Dict[str, Any]] = {}
        for row in rows:
            sid = _extract_session_id(row.get("meta_data"))
            if sid not in grouped:
                grouped[sid] = {
                    "session_id": sid,
                    "message_count": 0,
                    "last_message_at": row.get("created_at"),
                    "last_role": row.get("role", ""),
                    "last_preview": _safe_preview(str(row.get("content", ""))),
                }
            grouped[sid]["message_count"] += 1

        sessions = sorted(
            grouped.values(),
            key=lambda x: x.get("last_message_at", ""),
            reverse=True,
        )[:cap]
        return {"ok": True, "sessions": sessions}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/admin/api/sessions/{session_id}/messages")
async def admin_session_messages(request: Request, session_id: str, limit: int = 200):
    """
    Read L0 messages by session.
    """
    try:
        _require_admin_access(request)
        if not _is_supabase_ready():
            return {
                "ok": True,
                "session_id": session_id,
                "messages": [],
                "warning": "Supabase is not configured. No session messages available.",
            }
        rows = _query_session_messages(session_id, limit=limit)
        items = []
        for row in rows:
            meta = row.get("meta_data") if isinstance(row.get("meta_data"), dict) else {}
            items.append(
                {
                    "id": row.get("id"),
                    "session_id": _extract_session_id(meta),
                    "role": row.get("role"),
                    "content": row.get("content"),
                    "created_at": row.get("created_at"),
                    "processed": row.get("processed"),
                    "source": meta.get("source", ""),
                    "modality": meta.get("modality", ""),
                    "emotion": meta.get("emotion", ""),
                    "user_emotion": meta.get("user_emotion", ""),
                    "assistant_emotion": meta.get("assistant_emotion", ""),
                }
            )
        return {"ok": True, "session_id": session_id, "messages": items}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/admin/api/sessions/{session_id}/persona")
async def admin_session_persona(request: Request, session_id: str):
    """
    Read current persona profile and latest exported file metadata.
    """
    try:
        _require_admin_access(request)
        if _is_supabase_ready():
            graph = get_graph()
            persona = await graph.get_persona_profile(session_id=session_id)
        else:
            persona = {
                "ok": False,
                "session_id": session_id,
                "profile": {},
                "items": [],
                "warning": "Supabase is not configured. Persona DB profile unavailable.",
            }
        latest = load_latest_persona_file(session_id)
        return {"ok": True, "session_id": session_id, "persona": persona, "latest_file": latest}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/admin/api/sessions/{session_id}/persona/files")
async def admin_session_persona_files(request: Request, session_id: str):
    """
    List persona export files under state/personas/{session_id}.
    """
    try:
        _require_admin_access(request)
        return {"ok": True, "session_id": session_id, "files": list_persona_files(session_id)}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/stats", response_model=StatsResponse)
async def get_stats():
    """Get system statistics"""
    try:
        if not _is_supabase_ready():
            raise HTTPException(
                status_code=503,
                detail="Supabase is not configured. Set SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY.",
            )

        client = create_client(
            os.getenv("SUPABASE_URL"),
            os.getenv("SUPABASE_SERVICE_ROLE_KEY")
        )

        # L0 stats
        l0_total = client.table("mem_l0_buffer").select("count", count="exact").execute().count
        l0_processed = client.table("mem_l0_buffer").select("count", count="exact").eq("processed", True).execute().count

        # L3 stats
        l3_entities = client.table("mem_l3_entities").select("count", count="exact").execute().count

        # Facts stats
        atomic_facts = client.table("mem_l3_atomic_facts").select("count", count="exact").execute().count

        # Compiled stats
        compiled = client.table("mem_l3_entities").select("count", count="exact").neq("description_md", "# {name}\n\n待编译...\n").execute().count

        return StatsResponse(
            l0_total=l0_total,
            l0_processed=l0_processed,
            l0_unprocessed=l0_total - l0_processed,
            l3_entities=l3_entities,
            atomic_facts=atomic_facts,
            compiled_entities=compiled
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Stats query failed: {e}")


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "service": "memos-multimodal",
        "timestamp": datetime.utcnow().isoformat(),
        "features": [
            "text",
            "image",
            "pdf",
            "doc",
            "audio_transcribe",
            "document_summarize",
            "ingest_transcript",
            "voice_turn",
            "tts",
            "admin",
        ],
    }


@app.get("/admin", response_class=HTMLResponse)
async def admin_page(request: Request):
    """Admin memory and persona console."""
    _require_admin_access(request)
    token = (request.query_params.get("token") or "").strip()
    try:
        with open("admin.html", "r", encoding="utf-8") as f:
            html = f.read()
    except FileNotFoundError:
        html = "<html><body><h3>admin.html not found</h3></body></html>"

    response = HTMLResponse(content=html)
    if ADMIN_REQUIRE_AUTH and token and ADMIN_API_TOKEN and secrets.compare_digest(token, ADMIN_API_TOKEN):
        response.set_cookie(
            key="admin_token",
            value=token,
            httponly=True,
            samesite="lax",
        )
    return response


@app.get("/", response_class=HTMLResponse)
async def root():
    """Root endpoint with multimodal HTML interface"""
    # 读取外部 chat.html 文件
    try:
        with open("chat.html", "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return """
    <!DOCTYPE html>
    <html lang="zh-CN">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>MemOS v2.1 - Multimodal AI Memory System</title>
        <style>
            * {
                margin: 0;
                padding: 0;
                box-sizing: border-box;
            }
            body {
                font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                min-height: 100vh;
                padding: 20px;
            }
            .container {
                max-width: 900px;
                margin: 0 auto;
                background: white;
                border-radius: 20px;
                box-shadow: 0 20px 60px rgba(0,0,0,0.3);
                overflow: hidden;
            }
            .header {
                background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
                color: white;
                padding: 30px;
                text-align: center;
            }
            .header h1 {
                font-size: 28px;
                margin-bottom: 10px;
            }
            .header p {
                opacity: 0.9;
                font-size: 14px;
            }
            .features {
                display: flex;
                justify-content: center;
                gap: 15px;
                margin-top: 15px;
                flex-wrap: wrap;
            }
            .feature-tag {
                background: rgba(255,255,255,0.2);
                padding: 5px 12px;
                border-radius: 15px;
                font-size: 12px;
            }
            .chat-container {
                padding: 20px;
                height: 500px;
                overflow-y: auto;
                background: #f8f9fa;
            }
            .message {
                margin-bottom: 20px;
                max-width: 80%;
                animation: fadeIn 0.3s ease;
            }
            @keyframes fadeIn {
                from { opacity: 0; transform: translateY(10px); }
                to { opacity: 1; transform: translateY(0); }
            }
            .message.user {
                margin-left: auto;
                text-align: right;
            }
            .message-bubble {
                display: inline-block;
                padding: 15px 20px;
                border-radius: 20px;
                font-size: 15px;
                line-height: 1.5;
                text-align: left;
            }
            .message.user .message-bubble {
                background: #667eea;
                color: white;
                border-bottom-right-radius: 4px;
            }
            .message.assistant .message-bubble {
                background: white;
                color: #333;
                border-bottom-left-radius: 4px;
                box-shadow: 0 2px 5px rgba(0,0,0,0.1);
            }
            .file-attachment {
                background: rgba(255,255,255,0.2);
                padding: 8px 12px;
                border-radius: 10px;
                margin-top: 8px;
                font-size: 13px;
                display: flex;
                align-items: center;
                gap: 8px;
            }
            .input-area {
                padding: 20px;
                background: white;
                border-top: 1px solid #eee;
            }
            .file-upload {
                margin-bottom: 15px;
            }
            .file-upload input[type="file"] {
                display: none;
            }
            .file-upload-label {
                display: inline-flex;
                align-items: center;
                gap: 8px;
                padding: 10px 20px;
                background: #f0f0f0;
                border-radius: 10px;
                cursor: pointer;
                font-size: 14px;
                transition: all 0.2s;
            }
            .file-upload-label:hover {
                background: #e0e0e0;
            }
            .selected-files {
                margin-top: 10px;
                display: flex;
                flex-wrap: wrap;
                gap: 8px;
            }
            .file-tag {
                background: #e3f2fd;
                color: #1976d2;
                padding: 5px 12px;
                border-radius: 15px;
                font-size: 12px;
                display: flex;
                align-items: center;
                gap: 5px;
            }
            .file-tag button {
                background: none;
                border: none;
                color: #1976d2;
                cursor: pointer;
                font-size: 14px;
            }
            .text-input-row {
                display: flex;
                gap: 10px;
            }
            #message-input {
                flex: 1;
                padding: 15px 20px;
                border: 2px solid #e0e0e0;
                border-radius: 30px;
                font-size: 15px;
                outline: none;
                transition: border-color 0.3s;
            }
            #message-input:focus {
                border-color: #667eea;
            }
            #send-btn {
                padding: 15px 30px;
                background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
                color: white;
                border: none;
                border-radius: 30px;
                font-size: 15px;
                cursor: pointer;
                transition: all 0.2s;
            }
            #send-btn:hover {
                transform: translateY(-2px);
                box-shadow: 0 5px 20px rgba(102, 126, 234, 0.4);
            }
            #send-btn:disabled {
                opacity: 0.6;
                cursor: not-allowed;
                transform: none;
            }
            .typing-indicator {
                display: none;
                padding: 15px 20px;
            }
            .typing-indicator.active {
                display: block;
            }
            .typing-dots {
                display: inline-flex;
                gap: 5px;
            }
            .typing-dot {
                width: 8px;
                height: 8px;
                background: #999;
                border-radius: 50%;
                animation: typing 1.4s infinite;
            }
            .typing-dot:nth-child(2) { animation-delay: 0.2s; }
            .typing-dot:nth-child(3) { animation-delay: 0.4s; }
            @keyframes typing {
                0%, 60%, 100% { transform: translateY(0); }
                30% { transform: translateY(-10px); }
            }
            .empty-state {
                text-align: center;
                padding: 60px 20px;
                color: #999;
            }
            .empty-state-icon {
                font-size: 48px;
                margin-bottom: 20px;
            }
            .image-preview {
                max-width: 200px;
                max-height: 150px;
                border-radius: 10px;
                margin-top: 10px;
            }
        </style>
    </head>
    <body>
        <div class="container">
            <div class="header">
                <h1>MemOS v2.1</h1>
                <p>AI Memory System with Multimodal Support</p>
                <div class="features">
                    <span class="feature-tag">📝 Text</span>
                    <span class="feature-tag">🖼️ Images</span>
                    <span class="feature-tag">📄 PDF</span>
                    <span class="feature-tag">📎 Docs</span>
                </div>
            </div>

            <div class="chat-container" id="chat-container">
                <div class="empty-state">
                    <div class="empty-state-icon">🧠</div>
                    <p>Start a conversation with MemOS</p>
                    <p style="font-size: 12px; margin-top: 10px;">
                        You can upload images, PDFs, or documents for analysis.
                    </p>
                </div>
            </div>

            <div class="typing-indicator" id="typing-indicator">
                <div class="message assistant">
                    <div class="message-bubble">
                        <div class="typing-dots">
                            <div class="typing-dot"></div>
                            <div class="typing-dot"></div>
                            <div class="typing-dot"></div>
                        </div>
                    </div>
                </div>
            </div>

            <div class="input-area">
                <div class="file-upload">
                    <label for="file-input" class="file-upload-label">
                        📎 Attach Files (Images, PDF, DOC)
                    </label>
                    <input type="file" id="file-input" multiple
                           accept=".jpg,.jpeg,.png,.gif,.pdf,.doc,.docx,.txt">
                    <div class="selected-files" id="selected-files"></div>
                </div>

                <div class="text-input-row">
                    <input type="text" id="message-input"
                           placeholder="Type your message or just send files...">
                    <button id="send-btn">Send</button>
                </div>
            </div>
        </div>

        <script>
            const sessionId = 'multimodal-' + Math.random().toString(36).substr(2, 9);
            const chatContainer = document.getElementById('chat-container');
            const messageInput = document.getElementById('message-input');
            const sendBtn = document.getElementById('send-btn');
            const fileInput = document.getElementById('file-input');
            const selectedFiles = document.getElementById('selected-files');
            const typingIndicator = document.getElementById('typing-indicator');

            let currentFiles = [];

            // File selection handler
            fileInput.addEventListener('change', (e) => {
                currentFiles = Array.from(e.target.files);
                updateFileDisplay();
            });

            function updateFileDisplay() {
                selectedFiles.innerHTML = '';
                currentFiles.forEach((file, index) => {
                    const tag = document.createElement('div');
                    tag.className = 'file-tag';
                    tag.innerHTML = `
                        ${getFileIcon(file.type)} ${file.name}
                        <button onclick="removeFile(${index})">×</button>
                    `;
                    selectedFiles.appendChild(tag);
                });
            }

            function getFileIcon(mimeType) {
                if (mimeType.startsWith('image/')) return '🖼️';
                if (mimeType.includes('pdf')) return '📄';
                if (mimeType.includes('word') || mimeType.includes('document')) return '📝';
                return '📎';
            }

            function removeFile(index) {
                currentFiles.splice(index, 1);
                updateFileDisplay();
            }

            function addMessage(role, content, files = []) {
                const emptyState = chatContainer.querySelector('.empty-state');
                if (emptyState) emptyState.remove();

                const messageDiv = document.createElement('div');
                messageDiv.className = `message ${role}`;

                let fileHtml = '';
                if (files.length > 0) {
                    fileHtml = '<div style="margin-top: 8px;">' +
                        files.map(f => `<div class="file-attachment">📎 ${f.filename}</div>`).join('') +
                        '</div>';
                }

                messageDiv.innerHTML = `
                    <div class="message-bubble">
                        ${content}
                        ${fileHtml}
                    </div>
                `;

                chatContainer.appendChild(messageDiv);
                chatContainer.scrollTop = chatContainer.scrollHeight;
            }

            async function sendMessage() {
                const message = messageInput.value.trim();

                if (!message && currentFiles.length === 0) return;

                // Add user message
                addMessage('user', message || '[Files]', currentFiles.map(f => ({filename: f.name})));
                messageInput.value = '';

                // Show typing
                sendBtn.disabled = true;
                typingIndicator.classList.add('active');

                try {
                    let response;

                    if (currentFiles.length > 0) {
                        // Send with files
                        const formData = new FormData();
                        formData.append('message', message);
                        formData.append('session_id', sessionId);
                        currentFiles.forEach(file => formData.append('files', file));

                        response = await fetch('/chat/with-files', {
                            method: 'POST',
                            body: formData
                        });

                        currentFiles = [];
                        updateFileDisplay();
                        fileInput.value = '';
                    } else {
                        // Text only
                        response = await fetch('/chat', {
                            method: 'POST',
                            headers: {'Content-Type': 'application/json'},
                            body: JSON.stringify({message, session_id: sessionId})
                        });
                    }

                    const data = await response.json();

                    typingIndicator.classList.remove('active');
                    addMessage('assistant', data.response);

                } catch (error) {
                    typingIndicator.classList.remove('active');
                    addMessage('assistant', 'Sorry, an error occurred: ' + error.message);
                }

                sendBtn.disabled = false;
                messageInput.focus();
            }

            sendBtn.addEventListener('click', sendMessage);
            messageInput.addEventListener('keypress', (e) => {
                if (e.key === 'Enter') sendMessage();
            });
        </script>
    </body>
    </html>
    """


# ============================================================================
# Feishu Bot Integration
# ============================================================================

import json
import hmac
import hashlib
import base64
import httpx

# 飞书配置
FEISHU_APP_ID = os.getenv("FEISHU_APP_ID", "")
FEISHU_APP_SECRET = os.getenv("FEISHU_APP_SECRET", "")
FEISHU_VERIFICATION_TOKEN = os.getenv("FEISHU_VERIFICATION_TOKEN", "")
FEISHU_ENCRYPT_KEY = os.getenv("FEISHU_ENCRYPT_KEY", "")
FEISHU_BASE_URL = "https://open.feishu.cn/open-apis"

_token_cache = {"token": None, "expire_at": 0}

# 消息去重缓存（防止飞书重试导致重复回复）
_processed_messages = set()

async def get_feishu_token() -> str:
    """获取飞书tenant_access_token"""
    global _token_cache
    import time
    now = time.time()
    if _token_cache["token"] and _token_cache["expire_at"] > now + 60:
        return _token_cache["token"]

    url = f"{FEISHU_BASE_URL}/auth/v3/tenant_access_token/internal"
    async with httpx.AsyncClient() as client:
        resp = await client.post(url, json={
            "app_id": FEISHU_APP_ID,
            "app_secret": FEISHU_APP_SECRET
        })
        data = resp.json()
        if data.get("code") == 0:
            _token_cache["token"] = data["tenant_access_token"]
            _token_cache["expire_at"] = now + data["expire"]
            return _token_cache["token"]
    return ""

async def send_feishu_reply(chat_id: str, text: str):
    """发送回复到飞书"""
    if not FEISHU_APP_ID:
        return
    token = await get_feishu_token()
    if not token:
        return

    url = f"{FEISHU_BASE_URL}/im/v1/messages"
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    payload = {
        "receive_id": chat_id,
        "msg_type": "text",
        "content": json.dumps({"text": text})
    }

    async with httpx.AsyncClient() as client:
        await client.post(url, headers=headers, params={"receive_id_type": "chat_id"}, json=payload)

@app.post("/feishu/webhook")
async def feishu_webhook(request: Request):
    """飞书事件回调"""
    body = await request.body()
    data = json.loads(body.decode('utf-8'))

    # URL验证
    if data.get("type") == "url_verification":
        return {"challenge": data.get("challenge")}

    # Token验证（适配飞书新版事件格式）
    # 飞书 token 可能在 header 的 token 字段，也可能在 body 的 token 字段
    received_token = data.get("token") or data.get("header", {}).get("token")
    if FEISHU_VERIFICATION_TOKEN and received_token != FEISHU_VERIFICATION_TOKEN:
        print(f"[DEBUG] Token mismatch!")
        print(f"[DEBUG] Expected: {FEISHU_VERIFICATION_TOKEN[:10]}...")
        print(f"[DEBUG] Received: {received_token[:10] if received_token else 'None'}...")
        print(f"[DEBUG] Full data keys: {list(data.keys())}")
        raise HTTPException(status_code=401)

    # 处理消息事件
    event_type = data.get("header", {}).get("event_type")
    if event_type == "im.message.receive_v1":
        event = data.get("event", {})
        message = event.get("message", {})

        # 时间戳过滤：忽略超过5分钟的消息（防止飞书重试旧消息）
        import time
        current_time = time.time()
        try:
            message_time_ms = int(message.get("create_time", 0))
            message_time = message_time_ms / 1000 if message_time_ms else current_time
        except (ValueError, TypeError):
            message_time = current_time
        time_diff = current_time - message_time

        if time_diff > 300:  # 5分钟 = 300秒
            print(f"[Feishu] 消息太旧({time_diff:.0f}秒前)，跳过")
            return {"code": 0}

        # 消息去重检查
        message_id = message.get("message_id")
        if message_id in _processed_messages:
            print(f"[Feishu] 消息已处理过，跳过: {message_id[:20]}...")
            return {"code": 0}

        # 立即标记为已处理并返回（防止飞书重试）
        _processed_messages.add(message_id)

        # 异步处理消息（不阻塞响应）
        asyncio.create_task(_handle_feishu_message(event, message))

    return {"code": 0}


async def _handle_feishu_message(event: dict, message: dict):
    """异步处理飞书消息（在后台运行）"""
    try:
        chat_type = message.get("chat_type")
        chat_id = message.get("chat_id")

        # 解析消息内容
        content = json.loads(message.get("content", "{}"))
        text = content.get("text", "")

        # 生成session_id
        sender = event.get("sender", {}).get("sender_id", {})
        open_id = sender.get("open_id", "")
        session_id = f"feishu-p2p-{open_id}" if chat_type == "p2p" else f"feishu-group-{chat_id}"

        print(f"[Feishu] 处理消息: {text[:50]}... 会话: {session_id}")

        # 调用MemOS生成回复
        result = await chat(user_input=text, session_id=session_id)
        response_text = result.get("response", "抱歉，处理失败")

        # 发送回复
        await send_feishu_reply(chat_id, response_text)
        print(f"[Feishu] 回复已发送")
    except Exception as e:
        print(f"[ERROR] Feishu处理失败: {e}")


@app.get("/feishu/health")
async def feishu_health_check():
    """飞书机器人健康检查"""
    return {
        "status": "ok",
        "service": "feishu-bot",
        "app_id_configured": bool(FEISHU_APP_ID),
        "app_secret_configured": bool(FEISHU_APP_SECRET),
        "verification_token_configured": bool(FEISHU_VERIFICATION_TOKEN)
    }


# ============================================================================
# Run
# ============================================================================

if __name__ == "__main__":
    import uvicorn
    import time
    import sys

    port = int(os.getenv("PORT", 8000))
    print(f"[STARTUP] Port: {port}", flush=True)
    print(f"[STARTUP] Starting Multimodal Server on http://0.0.0.0:{port}", flush=True)

    try:
        uvicorn.run(
            app,
            host="0.0.0.0",
            port=port,
            log_level="info",
            access_log=True,
            loop="asyncio"
        )
    except Exception as e:
        print(f"[ERROR] Server crashed: {e}", flush=True)
        import traceback
        traceback.print_exc()
        sys.exit(1)
