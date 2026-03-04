"""
Perception Module - multimodal input handling.

Provides:
- image understanding
- audio transcription (real API call, no placeholder)
- document text extraction + memory-oriented summary
"""

import base64
import mimetypes
import os
from pathlib import Path
from typing import Dict, Optional, Tuple
from urllib.parse import urlparse

import requests
from langchain_core.messages import HumanMessage

from llm_factory import get_vision_llm


def _is_url(path: str) -> bool:
    """Check whether input is a network URL."""
    parsed = urlparse(path)
    return parsed.scheme in ("http", "https")


def _read_bytes(file_url: str, timeout: int = 60) -> Tuple[bytes, str]:
    """
    Read bytes from a URL or local path.

    Returns:
        (bytes_content, inferred_mime_type)
    """
    if _is_url(file_url):
        response = requests.get(file_url, timeout=timeout)
        response.raise_for_status()
        content = response.content
        content_type = response.headers.get("Content-Type", "")
        if not content_type or content_type == "application/octet-stream":
            content_type, _ = mimetypes.guess_type(file_url)
        mime_type = content_type or "application/octet-stream"
        return content, mime_type

    with open(file_url, "rb") as f:
        content = f.read()
    mime_type, _ = mimetypes.guess_type(file_url)
    return content, mime_type or "application/octet-stream"


def _fetch_image_base64(file_url: str) -> Tuple[str, str]:
    """Load image and convert to base64 data URL payload."""
    content, mime_type = _read_bytes(file_url, timeout=30)
    if not mime_type.startswith("image/"):
        mime_type = "image/jpeg"
    base64_data = base64.b64encode(content).decode("utf-8")
    return base64_data, mime_type


def _build_vision_message(
    image_base64: str, mime_type: str, prompt: Optional[str] = None
) -> HumanMessage:
    """Build structured image message for vision model."""
    default_prompt = (
        "请详细描述这张图片内容，输出以下信息：\n"
        "1) 主场景与主体\n"
        "2) 关键元素和关系\n"
        "3) 图片中的可见文字\n"
        "4) 对记忆系统有价值的信息摘要"
    )

    return HumanMessage(
        content=[
            {"type": "text", "text": prompt or default_prompt},
            {
                "type": "image_url",
                "image_url": {
                    "url": f"data:{mime_type};base64,{image_base64}",
                    "detail": "auto",
                },
            },
        ]
    )


def process_image(file_url: str, prompt: Optional[str] = None) -> str:
    """Process image and return textual description."""
    image_base64, mime_type = _fetch_image_base64(file_url)
    message = _build_vision_message(image_base64, mime_type, prompt)
    llm = get_vision_llm()
    response = llm.invoke([message])
    return str(response.content).strip()


def _resolve_audio_transcribe_config() -> Optional[Dict[str, str]]:
    """
    Resolve speech transcription endpoint configuration.

    Priority:
    1) AUDIO_TRANSCRIBE_* explicit config
    2) OPENAI_API_KEY + optional OPENAI_BASE_URL
    """
    api_key = (
        os.getenv("AUDIO_TRANSCRIBE_API_KEY", "").strip()
        or os.getenv("OPENAI_API_KEY", "").strip()
    )
    base_url = os.getenv("AUDIO_TRANSCRIBE_BASE_URL", "").strip()
    if not base_url and os.getenv("OPENAI_API_KEY", "").strip():
        base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").strip()
    model = os.getenv("AUDIO_TRANSCRIBE_MODEL", "gpt-4o-mini-transcribe").strip()

    if not api_key or not base_url:
        return None

    return {
        "api_key": api_key,
        "endpoint": f"{base_url.rstrip('/')}/audio/transcriptions",
        "model": model,
    }


def _transcribe_audio_text(file_url: str) -> str:
    """
    Transcribe audio file into text using OpenAI-compatible transcription API.
    """
    cfg = _resolve_audio_transcribe_config()
    if not cfg:
        return (
            "[音频转写未配置] 请在 .env 设置 AUDIO_TRANSCRIBE_API_KEY "
            "和 AUDIO_TRANSCRIBE_BASE_URL（或 OPENAI_API_KEY）。"
        )

    try:
        content, mime_type = _read_bytes(file_url, timeout=90)
    except Exception as e:
        return f"[音频读取失败] {e}"

    file_name = Path(urlparse(file_url).path).name or "audio.wav"
    guessed_mime = mime_type if mime_type.startswith("audio/") else "audio/wav"

    try:
        response = requests.post(
            cfg["endpoint"],
            headers={"Authorization": f"Bearer {cfg['api_key']}"},
            files={"file": (file_name, content, guessed_mime)},
            data={
                "model": cfg["model"],
                "language": "zh",
                "response_format": "json",
            },
            timeout=120,
        )
        response.raise_for_status()
        data = response.json()
        text = (data.get("text") or "").strip()
        if not text:
            return "[音频转写为空] 模型返回了空文本。"
        return text
    except Exception as e:
        return f"[音频转写失败] {e}"


def _summarize_text_for_memory(raw_text: str, source_type: str) -> str:
    """
    Summarize long content into memory-friendly notes.
    """
    text = raw_text.strip()
    if not text:
        return "未提取到可归纳内容。"

    sample = text[:12000]
    llm = get_vision_llm()
    prompt = (
        f"你是数字人记忆整理助手。请将以下{source_type}内容整理为简洁中文摘要。\n"
        "输出格式（严格按标题）：\n"
        "【一句话结论】\n"
        "【关键事实】(3-6条)\n"
        "【行动项】(如无则写 无)\n"
        "【建议写入记忆库标签】(3-8个)\n\n"
        f"原始内容：\n{sample}"
    )
    try:
        response = llm.invoke([HumanMessage(content=prompt)])
        return str(response.content).strip()
    except Exception as e:
        fallback = sample[:800]
        return f"归纳失败（{e}），原文片段：\n{fallback}"


def transcribe_audio_payload(file_url: str) -> Dict:
    """
    Return structured audio transcription payload.
    """
    transcript = _transcribe_audio_text(file_url)
    if transcript.startswith("[音频"):
        return {
            "ok": False,
            "transcript": "",
            "summary": "",
            "error": transcript,
        }

    summary = _summarize_text_for_memory(transcript, source_type="语音")
    return {
        "ok": True,
        "transcript": transcript,
        "summary": summary,
        "error": "",
    }


def process_audio(file_url: str) -> str:
    """Process audio and return merged text for downstream chat memory."""
    payload = transcribe_audio_payload(file_url)
    if not payload["ok"]:
        return payload["error"]

    return (
        f"[语音转写]\n{payload['transcript']}\n\n"
        f"[语音归纳]\n{payload['summary']}"
    )


def _process_pdf(content_bytes: bytes, source: str) -> str:
    """Extract raw text from PDF."""
    try:
        from PyPDF2 import PdfReader
        import io

        reader = PdfReader(io.BytesIO(content_bytes))
        text_parts = []
        for i, page in enumerate(reader.pages):
            text = page.extract_text()
            if text:
                text_parts.append(f"--- 第{i+1}页 ---\n{text}")
        return "\n\n".join(text_parts) if text_parts else f"[PDF无可提取文本] {source}"
    except ImportError:
        return "[PDF处理依赖缺失] 请安装 PyPDF2。"
    except Exception as e:
        return f"[PDF解析失败] {e}"


def _process_docx(content_bytes: bytes, source: str) -> str:
    """Extract raw text from DOCX."""
    try:
        from docx import Document
        import io

        doc = Document(io.BytesIO(content_bytes))
        text_parts = [p.text for p in doc.paragraphs if p.text and p.text.strip()]
        return "\n".join(text_parts) if text_parts else f"[DOCX无可提取文本] {source}"
    except ImportError:
        return "[DOCX处理依赖缺失] 请安装 python-docx。"
    except Exception as e:
        return f"[DOCX解析失败] {e}"


def extract_document_text_only(file_url: str, mime_type: str) -> str:
    """Extract plain text from document without summarization."""
    try:
        content_bytes, inferred_mime = _read_bytes(file_url, timeout=90)
    except Exception as e:
        return f"[文档读取失败] {e}"

    actual_mime = mime_type or inferred_mime
    if actual_mime == "application/pdf":
        return _process_pdf(content_bytes, file_url)
    if actual_mime in (
        "application/msword",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ):
        return _process_docx(content_bytes, file_url)
    if actual_mime.startswith("text/"):
        try:
            return content_bytes.decode("utf-8")
        except UnicodeDecodeError:
            return content_bytes.decode("gbk", errors="ignore")

    return f"[不支持的文档类型] {actual_mime}"


def summarize_document_payload(file_url: str, mime_type: str) -> Dict:
    """
    Return structured payload for document extraction + summary.
    """
    raw_text = extract_document_text_only(file_url, mime_type).strip()
    if not raw_text or raw_text.startswith("["):
        return {
            "ok": False,
            "raw_text": raw_text,
            "summary": "",
            "error": raw_text or "[文档解析失败]",
        }

    summary = _summarize_text_for_memory(raw_text, source_type="文档")
    return {
        "ok": True,
        "raw_text": raw_text,
        "summary": summary,
        "error": "",
    }


def process_document(file_url: str, mime_type: str) -> str:
    """Process document and return compact memory-friendly text."""
    payload = summarize_document_payload(file_url, mime_type)
    if not payload["ok"]:
        return payload["error"]

    excerpt = payload["raw_text"][:1800]
    return (
        f"[文档归纳]\n{payload['summary']}\n\n"
        f"[文档摘录]\n{excerpt}"
    )


def process_attachment(file_url: str, mime_type: str) -> str:
    """
    Unified multimodal entry.
    """
    if mime_type.startswith("image/"):
        return process_image(file_url)
    if mime_type.startswith("audio/"):
        return process_audio(file_url)
    if mime_type in (
        "application/pdf",
        "application/msword",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "text/plain",
        "text/markdown",
        "text/html",
    ):
        return process_document(file_url, mime_type)
    if mime_type.startswith("video/"):
        return f"[视频暂不支持] 类型: {mime_type}, 地址: {file_url}"
    return f"[未知附件类型] {mime_type}, 地址: {file_url}"


# Backward-compatible aliases
extract_image_text = process_image
transcribe_audio = process_audio
extract_document_text = extract_document_text_only
