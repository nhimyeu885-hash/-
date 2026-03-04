"""Persona V2 trainer for memo-main."""

import asyncio
import hashlib
import json
import os
import re
import secrets
import threading
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from supabase import Client

from llm_factory import get_system_llm
from search_tool import SearchTool

load_dotenv()

PERSONA_PRESETS: Dict[str, Dict[str, str]] = {
    "analyst": {
        "name": "分析型",
        "description": "偏结构化、分层拆解问题、先结论后论据。",
        "style_hint": "回答以结构化分析为先，结论明确，步骤清晰。",
    },
    "coach": {
        "name": "教练型",
        "description": "偏启发和行动建议，强调可执行与复盘。",
        "style_hint": "回答先明确目标，再给可执行行动和复盘点。",
    },
    "rigorous": {
        "name": "严谨型",
        "description": "偏风险控制与证据意识，避免过度推断。",
        "style_hint": "回答强调事实边界、风险提醒和假设条件。",
    },
}
DEFAULT_PERSONA_KEYS = list(PERSONA_PRESETS.keys())


def _utc_now() -> datetime:
    return datetime.utcnow()


def _utc_now_iso() -> str:
    return _utc_now().isoformat()


def _safe_int(value: Any, fallback: int) -> int:
    try:
        return int(value)
    except Exception:
        return fallback


def _safe_bool(value: str, fallback: bool) -> bool:
    v = (value or "").strip().lower()
    if not v:
        return fallback
    if v in {"1", "true", "yes", "on"}:
        return True
    if v in {"0", "false", "no", "off"}:
        return False
    return fallback


def _safe_text(value: Any, max_len: int = 1600) -> str:
    text = str(value or "").strip()
    if len(text) <= max_len:
        return text
    return f"{text[:max_len]}..."


def _safe_list(value: Any, limit: int = 8, item_max_len: int = 80) -> List[str]:
    if not isinstance(value, list):
        return []
    result: List[str] = []
    seen = set()
    for item in value:
        text = _safe_text(item, item_max_len)
        if not text or text in seen:
            continue
        seen.add(text)
        result.append(text)
        if len(result) >= limit:
            break
    return result


def _safe_persona_keys(keys: Optional[List[str]]) -> List[str]:
    if not keys:
        return list(DEFAULT_PERSONA_KEYS)
    output: List[str] = []
    seen = set()
    for key in keys:
        clean = str(key or "").strip().lower()
        if not clean or clean in seen:
            continue
        if clean not in PERSONA_PRESETS:
            continue
        seen.add(clean)
        output.append(clean)
    return output or list(DEFAULT_PERSONA_KEYS)


class PersonaAutoTrainer:
    """Autonomous persona trainer with draft->review->active workflow."""

    def __init__(self, supabase: Client):
        self.supabase = supabase
        self.llm = get_system_llm()
        self.search_tool = SearchTool()

        self.enabled = _safe_bool(os.getenv("PERSONA_AUTO_TRAIN_ENABLED", "true"), True)
        self.min_total_messages = max(1, _safe_int(os.getenv("PERSONA_AUTO_TRAIN_MIN_MESSAGES", "8"), 8))
        min_delta_raw = os.getenv("PERSONA_AUTO_TRAIN_MIN_DELTA", os.getenv("PERSONA_AUTO_TRAIN_MIN_MESSAGES", "8"))
        self.min_delta = max(1, _safe_int(min_delta_raw, 8))
        self.min_interval_minutes = max(1, _safe_int(os.getenv("PERSONA_AUTO_TRAIN_MIN_INTERVAL_MINUTES", "20"), 20))
        self.lookback_messages = max(20, _safe_int(os.getenv("PERSONA_AUTO_TRAIN_LOOKBACK_MESSAGES", "120"), 120))
        self.prompt_messages = max(20, _safe_int(os.getenv("PERSONA_AUTO_TRAIN_PROMPT_MESSAGES", "60"), 60))
        self.count_scan_limit = max(400, _safe_int(os.getenv("PERSONA_AUTO_TRAIN_COUNT_SCAN_LIMIT", "5000"), 5000))
        self.external_lookback_days = max(1, _safe_int(os.getenv("PERSONA_EXTERNAL_LOOKBACK_DAYS", "7"), 7))
        self.external_max_items = max(1, _safe_int(os.getenv("PERSONA_EXTERNAL_MAX_ITEMS", "10"), 10))
        self.system_model_name = str(os.getenv("SYSTEM_MODEL", "system-model")).strip() or "system-model"
        self.admin_token = str(os.getenv("PERSONA_ADMIN_TOKEN", "")).strip()

        debounce_ms = max(500, _safe_int(os.getenv("PERSONA_AUTO_TRAIN_DEBOUNCE_MS", "6000"), 6000))
        self.debounce_seconds = max(
            1,
            _safe_int(os.getenv("PERSONA_AUTO_TRAIN_DEBOUNCE_SECONDS", str(int(debounce_ms / 1000))), int(debounce_ms / 1000)),
        )

        self.whitelist_file = Path(os.getenv("PERSONA_SOURCE_WHITELIST_FILE", "state/persona_source_whitelist.json"))
        self._ensure_whitelist_file()

        self._run_lock = threading.Lock()
        self._running_users: set[str] = set()
        self._debounce_lock = threading.Lock()
        self._debounce_tasks: Dict[str, asyncio.Task] = {}

    def canonical_user_id(self, user_id: str = "", session_id: str = "") -> str:
        clean_user = str(user_id or "").strip()
        clean_session = str(session_id or "").strip()
        if clean_user and clean_session and clean_user != clean_session:
            raise ValueError("user_id and session_id are both present but not equal")
        return clean_user or clean_session or "default"

    def validate_admin_token(self, token: str) -> bool:
        incoming = str(token or "").strip()
        if not self.admin_token or not incoming:
            return False
        return secrets.compare_digest(incoming, self.admin_token)

    def get_presets(self) -> Dict[str, Any]:
        return {
            "ok": True,
            "presets": [
                {
                    "persona_key": key,
                    "name": value["name"],
                    "description": value["description"],
                    "default": key == "analyst",
                }
                for key, value in PERSONA_PRESETS.items()
            ],
            "default_persona_key": "analyst",
        }

    async def mark_dirty(self, user_id: str = "", session_id: str = "") -> Dict[str, Any]:
        canonical = self.canonical_user_id(user_id=user_id, session_id=session_id)
        return await asyncio.to_thread(self._mark_dirty_sync, canonical)

    async def schedule_debounced_train(
        self,
        user_id: str = "",
        session_id: str = "",
        force: bool = False,
        persona_keys: Optional[List[str]] = None,
        reason: str = "debounce",
    ) -> Dict[str, Any]:
        canonical = self.canonical_user_id(user_id=user_id, session_id=session_id)
        keys = _safe_persona_keys(persona_keys)

        with self._debounce_lock:
            previous = self._debounce_tasks.get(canonical)
            if previous and not previous.done():
                previous.cancel()
            task = asyncio.create_task(self._debounce_runner(canonical, force, keys, reason))
            self._debounce_tasks[canonical] = task

        return {"ok": True, "queued": True, "user_id": canonical, "wait_seconds": self.debounce_seconds}

    async def maybe_train(
        self,
        user_id: str = "",
        session_id: str = "",
        force: bool = False,
        persona_keys: Optional[List[str]] = None,
        reason: str = "manual",
    ) -> Dict[str, Any]:
        canonical = self.canonical_user_id(user_id=user_id, session_id=session_id)
        keys = _safe_persona_keys(persona_keys)

        if not self.enabled and not force:
            return {"ok": True, "trained": False, "skipped": True, "reason": "disabled", "user_id": canonical}

        if not self._acquire_run_slot(canonical):
            active = await asyncio.to_thread(self._get_profile_sync, canonical, "analyst", "active")
            return {
                "ok": True,
                "trained": False,
                "skipped": True,
                "reason": "already-running",
                "user_id": canonical,
                "profile": active.get("profile"),
                "jobs": [],
            }

        try:
            return await asyncio.to_thread(self._maybe_train_sync, canonical, force, keys, reason)
        finally:
            self._release_run_slot(canonical)

    async def get_profile(
        self,
        user_id: str = "",
        session_id: str = "",
        persona_key: str = "analyst",
        status: str = "active",
    ) -> Dict[str, Any]:
        canonical = self.canonical_user_id(user_id=user_id, session_id=session_id)
        return await asyncio.to_thread(self._get_profile_sync, canonical, persona_key, status)

    async def list_review_queue(self, user_id: str = "", persona_key: str = "", limit: int = 100) -> Dict[str, Any]:
        return await asyncio.to_thread(self._list_review_queue_sync, user_id, persona_key, limit)

    async def approve_profile(self, profile_id: str, reviewer: str) -> Dict[str, Any]:
        return await asyncio.to_thread(self._approve_profile_sync, profile_id, reviewer)

    async def reject_profile(self, profile_id: str, reviewer: str, reason: str) -> Dict[str, Any]:
        return await asyncio.to_thread(self._reject_profile_sync, profile_id, reviewer, reason)

    async def refresh_external(self, force: bool = False) -> Dict[str, Any]:
        sources = self._load_whitelist_sources()
        fetched: List[Dict[str, Any]] = []
        errors: List[str] = []
        now_iso = _utc_now_iso()

        for source in sources:
            if not source.get("enabled", True):
                continue
            source_key = str(source.get("source_key", "")).strip()
            domain = str(source.get("domain", "")).strip()
            seed_query = str(source.get("seed_query", "")).strip()
            if not source_key or not domain:
                continue

            try:
                source_row = self._upsert_external_source(source_key, domain, seed_query, bool(source.get("enabled", True)), int(source.get("priority", 100)))
                query = f"site:{domain} {seed_query}".strip()
                raw_text = await self.search_tool.search(query, num_results=5)
                if not str(raw_text or "").strip():
                    continue

                summary = _safe_text(raw_text, 1800)
                material_hash = hashlib.sha256(summary.encode("utf-8")).hexdigest()
                material_url = self._extract_first_url(raw_text) or f"https://{domain}/"
                title = f"{source_key}: {seed_query or domain}"

                material = self._upsert_external_material(
                    source_id=source_row["id"],
                    url=material_url,
                    title=title,
                    content_hash=material_hash,
                    summary=summary,
                    raw_excerpt=_safe_text(raw_text, 4000),
                    fetched_at=now_iso,
                )
                fetched.append({"source_key": source_key, "domain": domain, "query": query, "material_id": material.get("id"), "action": material.get("action")})
            except Exception as e:
                errors.append(f"{source_key}: {e}")

        self._mark_stale_external_materials()
        return {"ok": len(errors) == 0, "fetched_count": len(fetched), "fetched": fetched, "errors": errors, "forced": bool(force)}

    async def _debounce_runner(self, user_id: str, force: bool, persona_keys: List[str], reason: str):
        try:
            await asyncio.sleep(self.debounce_seconds)
            result = await self.maybe_train(user_id=user_id, force=force, persona_keys=persona_keys, reason=reason)
            if result.get("reason", "").startswith("interval-not-reached"):
                wait_seconds = max(1, _safe_int(result.get("next_retry_seconds"), 1))
                await asyncio.sleep(wait_seconds)
                await self.maybe_train(user_id=user_id, force=False, persona_keys=persona_keys, reason="interval")
        except asyncio.CancelledError:
            return
        except Exception as e:
            print(f"[PersonaAutoTrainer] debounced train failed for {user_id}: {e}")
        finally:
            with self._debounce_lock:
                task = self._debounce_tasks.get(user_id)
                if task and task.done():
                    self._debounce_tasks.pop(user_id, None)

    def _acquire_run_slot(self, user_id: str) -> bool:
        with self._run_lock:
            if user_id in self._running_users:
                return False
            self._running_users.add(user_id)
            return True

    def _release_run_slot(self, user_id: str) -> None:
        with self._run_lock:
            self._running_users.discard(user_id)

    def _mark_dirty_sync(self, user_id: str) -> Dict[str, Any]:
        now_iso = _utc_now_iso()
        try:
            existing = (
                self.supabase.table("mem_persona_train_state")
                .select("user_id")
                .eq("user_id", user_id)
                .limit(1)
                .execute()
            )
            if existing.data:
                self.supabase.table("mem_persona_train_state").update({"dirty": True, "updated_at": now_iso}).eq("user_id", user_id).execute()
            else:
                self.supabase.table("mem_persona_train_state").insert(
                    {
                        "user_id": user_id,
                        "last_message_count": 0,
                        "last_train_at": None,
                        "dirty": True,
                        "updated_at": now_iso,
                    }
                ).execute()
            return {"ok": True, "user_id": user_id, "dirty": True}
        except Exception as e:
            return {"ok": False, "user_id": user_id, "error": str(e)}

    def _maybe_train_sync(self, user_id: str, force: bool, persona_keys: List[str], reason: str) -> Dict[str, Any]:
        message_count, messages = self._load_user_messages(user_id)
        if message_count == 0:
            self._upsert_train_state(user_id=user_id, last_message_count=0, last_train_at=None, dirty=False)
            return {"ok": True, "trained": False, "skipped": True, "reason": "no-messages", "user_id": user_id, "jobs": []}

        state = self._get_train_state(user_id)
        previous_count = _safe_int(state.get("last_message_count"), 0)
        delta = max(0, message_count - previous_count)
        last_train_at = str(state.get("last_train_at") or "").strip()

        if not force:
            if message_count < self.min_total_messages:
                self._upsert_train_state(user_id=user_id, last_message_count=message_count, last_train_at=last_train_at or None, dirty=False)
                return {"ok": True, "trained": False, "skipped": True, "reason": f"insufficient-total:{message_count}", "user_id": user_id, "jobs": []}
            if delta < self.min_delta:
                self._upsert_train_state(user_id=user_id, last_message_count=message_count, last_train_at=last_train_at or None, dirty=False)
                return {"ok": True, "trained": False, "skipped": True, "reason": f"delta-too-small:{delta}", "user_id": user_id, "jobs": []}
            if last_train_at:
                try:
                    elapsed = _utc_now() - datetime.fromisoformat(last_train_at)
                    min_interval = timedelta(minutes=self.min_interval_minutes)
                    if elapsed < min_interval:
                        wait_seconds = int((min_interval - elapsed).total_seconds())
                        self._upsert_train_state(user_id=user_id, last_message_count=previous_count, last_train_at=last_train_at, dirty=True)
                        return {
                            "ok": True,
                            "trained": False,
                            "skipped": True,
                            "reason": f"interval-not-reached:{int(elapsed.total_seconds())}",
                            "next_retry_seconds": max(1, wait_seconds),
                            "user_id": user_id,
                            "jobs": [],
                        }
                except Exception:
                    pass

        external_materials = self._load_recent_external_materials()
        training_messages = messages[-self.prompt_messages :]
        now_iso = _utc_now_iso()

        jobs: List[Dict[str, Any]] = []
        for persona_key in persona_keys:
            payload = self._build_persona_payload(user_id=user_id, persona_key=persona_key, messages=training_messages, external_materials=external_materials)
            next_version = self._next_profile_version(user_id, persona_key)
            inserted = self.supabase.table("mem_persona_profiles").insert(
                {
                    "user_id": user_id,
                    "persona_key": persona_key,
                    "version": next_version,
                    "status": "draft",
                    "profile_text": payload["profile_text"],
                    "traits": payload["traits"],
                    "do_nots": payload["do_nots"],
                    "response_style": payload["response_style"],
                    "source_memory_count": message_count,
                    "external_material_count": len(external_materials),
                    "train_reason": reason,
                    "model": payload.get("model", self.system_model_name),
                    "created_at": now_iso,
                }
            ).execute()

            row = inserted.data[0] if inserted.data else {}
            jobs.append({"persona_key": persona_key, "profile_id": row.get("id"), "version": row.get("version", next_version), "status": row.get("status", "draft")})

        self._upsert_train_state(user_id=user_id, last_message_count=message_count, last_train_at=now_iso, dirty=False)
        active_profile = self._get_profile_sync(user_id=user_id, persona_key="analyst", status="active").get("profile")
        return {
            "ok": True,
            "trained": True,
            "skipped": False,
            "reason": reason if reason else ("manual-force" if force else "trained"),
            "user_id": user_id,
            "message_count": message_count,
            "delta": delta,
            "jobs": jobs,
            "profile": active_profile,
        }

    def _build_persona_payload(self, user_id: str, persona_key: str, messages: List[Dict[str, Any]], external_materials: List[Dict[str, Any]]) -> Dict[str, Any]:
        preset = PERSONA_PRESETS.get(persona_key, PERSONA_PRESETS["analyst"])
        memory_lines: List[str] = []
        for row in messages:
            role = str(row.get("role", "user")).strip().lower()
            role = "assistant" if role in {"ai", "assistant"} else "user"
            content = _safe_text(row.get("content", ""), 220).replace("\n", " ")
            if content:
                memory_lines.append(f"- {role}: {content}")

        external_lines: List[str] = []
        for item in external_materials:
            title = _safe_text(item.get("title", ""), 80)
            summary = _safe_text(item.get("summary", ""), 260).replace("\n", " ")
            external_lines.append(f"- {title}: {summary}")

        prompt = [
            "You are a persona trainer for Chinese business research assistants.",
            "Return JSON only. No markdown. No explanation.",
            "JSON schema:",
            "{",
            '  "profile_text": "string (2-4 Chinese sentences)",',
            '  "traits": ["string"],',
            '  "do_nots": ["string"],',
            '  "response_style": "string (one sentence)"',
            "}",
            f"Persona key: {persona_key}",
            f"Persona style hint: {preset['style_hint']}",
            f"Persona description: {preset['description']}",
            "",
            f"User ID: {user_id}",
            "Conversation memory snippets:",
            "\n".join(memory_lines) if memory_lines else "- no memory",
            "",
            "External material snippets (whitelist):",
            "\n".join(external_lines) if external_lines else "- no external material",
            "",
            "Rules:",
            "1) Use only supported evidence from memory/external snippets.",
            "2) traits/do_nots max 8 items each, no duplicates.",
            "3) Keep actionable and suitable for business research partner scenarios.",
        ]

        raw = ""
        try:
            response = self.llm.invoke([HumanMessage(content="\n".join(prompt))])
            raw = str(response.content or "").strip()
        except Exception as e:
            print(f"[PersonaAutoTrainer] llm invoke failed ({persona_key}): {e}")

        parsed = self._parse_persona_json(raw)
        if parsed:
            parsed["model"] = self.system_model_name
            return parsed

        fallback = self._fallback_persona(persona_key, messages)
        fallback["model"] = f"{self.system_model_name}:fallback"
        return fallback

    def _parse_persona_json(self, raw: str) -> Optional[Dict[str, Any]]:
        if not raw:
            return None
        fenced = re.search(r"```json\s*([\s\S]+?)\s*```", raw, re.IGNORECASE)
        candidate = fenced.group(1) if fenced else raw
        obj = re.search(r"\{[\s\S]*\}", candidate)
        payload = obj.group(0) if obj else candidate
        try:
            data = json.loads(payload)
        except Exception:
            return None

        profile_text = _safe_text(data.get("profile_text", ""), 500)
        response_style = _safe_text(data.get("response_style", ""), 180)
        traits = _safe_list(data.get("traits"), limit=8, item_max_len=80)
        do_nots = _safe_list(data.get("do_nots"), limit=8, item_max_len=80)
        if not profile_text:
            return None
        return {
            "profile_text": profile_text,
            "traits": traits,
            "do_nots": do_nots,
            "response_style": response_style or "Give concise, practical and verifiable answers.",
        }

    def _fallback_persona(self, persona_key: str, messages: List[Dict[str, Any]]) -> Dict[str, Any]:
        preset = PERSONA_PRESETS.get(persona_key, PERSONA_PRESETS["analyst"])
        recent_user = [_safe_text(row.get("content", ""), 120) for row in messages if str(row.get("role", "")).lower() in {"user", "human"}]
        summary_tail = recent_user[-1] if recent_user else "近期业务调研与决策问题"
        return {
            "profile_text": f"你是{preset['name']}数字人。核心关注：{summary_tail}。输出要可执行、可复盘、可验证。",
            "traits": [preset["name"], "业务导向", "结果导向"],
            "do_nots": ["不要编造事实", "不要给出不可执行建议"],
            "response_style": preset["style_hint"],
        }

    def _load_user_messages(self, user_id: str) -> Tuple[int, List[Dict[str, Any]]]:
        rows = (
            self.supabase.table("mem_l0_buffer")
            .select("id, role, content, created_at, meta_data")
            .order("created_at", desc=True)
            .limit(self.count_scan_limit)
            .execute()
        ).data or []

        matched: List[Dict[str, Any]] = []
        for row in rows:
            meta = row.get("meta_data")
            if not isinstance(meta, dict):
                continue
            meta_user = str(meta.get("user_id", "")).strip()
            meta_session = str(meta.get("session_id", "")).strip()
            if meta_user == user_id or meta_session == user_id:
                matched.append(row)

        matched.sort(key=lambda x: x.get("created_at", ""))
        message_count = len(matched)
        if message_count > self.lookback_messages:
            matched = matched[-self.lookback_messages :]
        return message_count, matched

    def _get_train_state(self, user_id: str) -> Dict[str, Any]:
        result = (
            self.supabase.table("mem_persona_train_state")
            .select("user_id, last_message_count, last_train_at, dirty, updated_at")
            .eq("user_id", user_id)
            .limit(1)
            .execute()
        )
        if result.data:
            return result.data[0]
        return {"user_id": user_id, "last_message_count": 0, "last_train_at": None, "dirty": False, "updated_at": _utc_now_iso()}

    def _upsert_train_state(self, user_id: str, last_message_count: int, last_train_at: Optional[str], dirty: bool) -> None:
        now_iso = _utc_now_iso()
        existing = (
            self.supabase.table("mem_persona_train_state")
            .select("user_id")
            .eq("user_id", user_id)
            .limit(1)
            .execute()
        )
        payload = {
            "last_message_count": int(last_message_count),
            "last_train_at": last_train_at,
            "dirty": bool(dirty),
            "updated_at": now_iso,
        }
        if existing.data:
            self.supabase.table("mem_persona_train_state").update(payload).eq("user_id", user_id).execute()
        else:
            self.supabase.table("mem_persona_train_state").insert({"user_id": user_id, **payload}).execute()

    def _next_profile_version(self, user_id: str, persona_key: str) -> int:
        result = (
            self.supabase.table("mem_persona_profiles")
            .select("version")
            .eq("user_id", user_id)
            .eq("persona_key", persona_key)
            .order("version", desc=True)
            .limit(1)
            .execute()
        )
        if not result.data:
            return 1
        latest = _safe_int(result.data[0].get("version"), 0)
        return max(1, latest + 1)

    def _format_profile(self, row: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "id": row.get("id"),
            "user_id": row.get("user_id"),
            "persona_key": row.get("persona_key"),
            "version": row.get("version"),
            "status": row.get("status"),
            "profile_text": row.get("profile_text"),
            "traits": _safe_list(row.get("traits"), limit=8, item_max_len=80),
            "do_nots": _safe_list(row.get("do_nots"), limit=8, item_max_len=80),
            "response_style": row.get("response_style"),
            "source_memory_count": row.get("source_memory_count"),
            "external_material_count": row.get("external_material_count"),
            "train_reason": row.get("train_reason"),
            "model": row.get("model"),
            "created_at": row.get("created_at"),
            "reviewed_at": row.get("reviewed_at"),
            "reviewed_by": row.get("reviewed_by"),
            "reject_reason": row.get("reject_reason"),
            "activated_at": row.get("activated_at"),
        }

    def _get_profile_sync(self, user_id: str, persona_key: str, status: str) -> Dict[str, Any]:
        clean_key = persona_key if persona_key in PERSONA_PRESETS else "analyst"
        query = self.supabase.table("mem_persona_profiles").select("*").eq("user_id", user_id).eq("persona_key", clean_key)
        clean_status = str(status or "").strip().lower()
        if clean_status and clean_status != "latest":
            query = query.eq("status", clean_status)

        row_set = query.order("version", desc=True).limit(1).execute().data or []
        profile = self._format_profile(row_set[0]) if row_set else None
        return {"ok": True, "user_id": user_id, "persona_key": clean_key, "status": clean_status or "active", "profile": profile, "persona_missing": profile is None}

    def _list_review_queue_sync(self, user_id: str, persona_key: str, limit: int) -> Dict[str, Any]:
        cap = max(1, min(limit, 200))
        query = self.supabase.table("mem_persona_profiles").select("*").eq("status", "draft")
        clean_user = str(user_id or "").strip()
        clean_key = str(persona_key or "").strip().lower()
        if clean_user:
            query = query.eq("user_id", clean_user)
        if clean_key:
            query = query.eq("persona_key", clean_key)

        rows = query.order("created_at", desc=True).limit(cap).execute().data or []
        return {"ok": True, "count": len(rows), "items": [self._format_profile(row) for row in rows]}

    def _approve_profile_sync(self, profile_id: str, reviewer: str) -> Dict[str, Any]:
        clean_id = str(profile_id or "").strip()
        if not clean_id:
            return {"ok": False, "error": "profile_id is required"}

        draft = (
            self.supabase.table("mem_persona_profiles")
            .select("*")
            .eq("id", clean_id)
            .eq("status", "draft")
            .limit(1)
            .execute()
        ).data or []
        if not draft:
            return {"ok": False, "error": "draft profile not found"}

        row = draft[0]
        user_id = row.get("user_id")
        persona_key = row.get("persona_key")
        now_iso = _utc_now_iso()

        self.supabase.table("mem_persona_profiles").update({"status": "archived"}).eq("user_id", user_id).eq("persona_key", persona_key).eq("status", "active").execute()
        self.supabase.table("mem_persona_profiles").update({"status": "active", "reviewed_at": now_iso, "reviewed_by": reviewer, "activated_at": now_iso, "reject_reason": None}).eq("id", clean_id).execute()

        self._insert_review_log(clean_id, "approve", reviewer, "approved and activated")
        self._insert_review_log(clean_id, "activate", reviewer, "activated")
        active = self._get_profile_sync(str(user_id), str(persona_key), "active").get("profile")
        return {"ok": True, "profile": active}

    def _reject_profile_sync(self, profile_id: str, reviewer: str, reason: str) -> Dict[str, Any]:
        clean_id = str(profile_id or "").strip()
        clean_reason = _safe_text(reason or "rejected by reviewer", 500)
        if not clean_id:
            return {"ok": False, "error": "profile_id is required"}

        draft = (
            self.supabase.table("mem_persona_profiles")
            .select("id")
            .eq("id", clean_id)
            .eq("status", "draft")
            .limit(1)
            .execute()
        ).data or []
        if not draft:
            return {"ok": False, "error": "draft profile not found"}

        now_iso = _utc_now_iso()
        self.supabase.table("mem_persona_profiles").update({"status": "rejected", "reviewed_at": now_iso, "reviewed_by": reviewer, "reject_reason": clean_reason}).eq("id", clean_id).execute()
        self._insert_review_log(clean_id, "reject", reviewer, clean_reason)
        return {"ok": True, "profile_id": clean_id, "status": "rejected"}

    def _insert_review_log(self, profile_id: str, action: str, actor: str, comment: str) -> None:
        try:
            self.supabase.table("mem_persona_review_logs").insert(
                {
                    "persona_profile_id": profile_id,
                    "action": action,
                    "actor": actor,
                    "comment": _safe_text(comment, 1000),
                    "created_at": _utc_now_iso(),
                }
            ).execute()
        except Exception as e:
            print(f"[PersonaAutoTrainer] review log insert failed: {e}")

    def _load_recent_external_materials(self) -> List[Dict[str, Any]]:
        cutoff = (_utc_now() - timedelta(days=self.external_lookback_days)).isoformat()
        try:
            rows = (
                self.supabase.table("mem_persona_external_materials")
                .select("id, source_id, url, title, summary, raw_excerpt, fetched_at, status")
                .eq("status", "active")
                .gte("fetched_at", cutoff)
                .order("fetched_at", desc=True)
                .limit(self.external_max_items)
                .execute()
            ).data or []
            return rows
        except Exception as e:
            print(f"[PersonaAutoTrainer] load external materials failed: {e}")
            return []

    def _ensure_whitelist_file(self) -> None:
        if self.whitelist_file.exists():
            return
        self.whitelist_file.parent.mkdir(parents=True, exist_ok=True)
        default_sources = [
            {"source_key": "openai_docs", "domain": "platform.openai.com", "seed_query": "realtime api updates", "enabled": True, "priority": 10},
            {"source_key": "google_ai_docs", "domain": "ai.google.dev", "seed_query": "gemini release notes", "enabled": True, "priority": 20},
            {"source_key": "moonshot_docs", "domain": "platform.moonshot.cn", "seed_query": "model update announcement", "enabled": True, "priority": 30},
        ]
        self.whitelist_file.write_text(json.dumps(default_sources, ensure_ascii=False, indent=2), encoding="utf-8")

    def _load_whitelist_sources(self) -> List[Dict[str, Any]]:
        try:
            data = json.loads(self.whitelist_file.read_text(encoding="utf-8"))
            if not isinstance(data, list):
                return []
            items: List[Dict[str, Any]] = []
            for entry in data:
                if not isinstance(entry, dict):
                    continue
                source_key = str(entry.get("source_key", "")).strip()
                domain = str(entry.get("domain", "")).strip()
                if not source_key or not domain:
                    continue
                items.append({"source_key": source_key, "domain": domain, "seed_query": str(entry.get("seed_query", "")).strip(), "enabled": bool(entry.get("enabled", True)), "priority": _safe_int(entry.get("priority"), 100)})
            items.sort(key=lambda x: x["priority"])
            return items
        except Exception as e:
            print(f"[PersonaAutoTrainer] load whitelist failed: {e}")
            return []

    def _upsert_external_source(self, source_key: str, domain: str, seed_query: str, enabled: bool, priority: int) -> Dict[str, Any]:
        existing = self.supabase.table("mem_persona_external_sources").select("*").eq("source_key", source_key).limit(1).execute().data or []
        now_iso = _utc_now_iso()
        payload = {"domain": domain, "seed_query": seed_query, "enabled": enabled, "priority": priority, "updated_at": now_iso}
        if existing:
            source_id = existing[0]["id"]
            self.supabase.table("mem_persona_external_sources").update(payload).eq("id", source_id).execute()
            return {**existing[0], **payload}
        inserted = self.supabase.table("mem_persona_external_sources").insert({"source_key": source_key, **payload, "created_at": now_iso}).execute()
        return inserted.data[0]

    def _upsert_external_material(self, source_id: str, url: str, title: str, content_hash: str, summary: str, raw_excerpt: str, fetched_at: str) -> Dict[str, Any]:
        existing = self.supabase.table("mem_persona_external_materials").select("id").eq("url", url).eq("content_hash", content_hash).limit(1).execute().data or []
        payload = {
            "source_id": source_id,
            "url": url,
            "title": title,
            "content_hash": content_hash,
            "summary": summary,
            "raw_excerpt": raw_excerpt,
            "fetched_at": fetched_at,
            "published_at": fetched_at,
            "status": "active",
        }
        if existing:
            material_id = existing[0]["id"]
            self.supabase.table("mem_persona_external_materials").update(payload).eq("id", material_id).execute()
            return {"id": material_id, "action": "update"}

        inserted = self.supabase.table("mem_persona_external_materials").insert(payload).execute()
        material_id = inserted.data[0]["id"] if inserted.data else None
        return {"id": material_id, "action": "insert"}

    def _mark_stale_external_materials(self) -> None:
        cutoff = (_utc_now() - timedelta(days=self.external_lookback_days)).isoformat()
        try:
            self.supabase.table("mem_persona_external_materials").update({"status": "stale"}).lt("fetched_at", cutoff).eq("status", "active").execute()
        except Exception as e:
            print(f"[PersonaAutoTrainer] mark stale external materials failed: {e}")

    def _extract_first_url(self, text: str) -> Optional[str]:
        if not text:
            return None
        match = re.search(r"https?://[^\s]+", text)
        if not match:
            return None
        return match.group(0).rstrip(").,")
