"""Zeabur scheduler: run periodic maintenance tasks in one process."""

import os
import subprocess
import sys
import time
from datetime import datetime
from zoneinfo import ZoneInfo

from dotenv import load_dotenv

load_dotenv()

SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")


def log(message: str) -> None:
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)


def now_shanghai() -> datetime:
    return datetime.now(SHANGHAI_TZ)


def check_env() -> bool:
    log("Checking environment variables...")
    required = ["SYSTEM_API_KEY", "SYSTEM_BASE_URL", "SUPABASE_URL", "SUPABASE_SERVICE_ROLE_KEY"]
    ok = True
    for key in required:
        value = os.getenv(key, "")
        if value:
            log(f"  OK {key}: {value[:10]}...")
        else:
            log(f"  MISSING {key}")
            ok = False
    return ok


def run_python_task(args: list[str], timeout: int, label: str) -> bool:
    log(f"[{label}] Starting {' '.join(args)}")
    try:
        result = subprocess.run(
            [sys.executable, *args],
            capture_output=True,
            text=True,
            timeout=timeout,
            encoding="utf-8",
            errors="ignore",
        )
        if result.returncode == 0:
            log(f"[{label}] Completed successfully")
            return True
        log(f"[{label}] Error: {(result.stderr or result.stdout)[:300]}")
        return False
    except Exception as exc:
        log(f"[{label}] Exception: {exc}")
        return False


def run_extractor() -> bool:
    return run_python_task(["batch_extractor.py", "--once"], timeout=300, label="EXTRACTOR")


def run_compiler() -> bool:
    return run_python_task(["compiler.py", "--once"], timeout=300, label="COMPILER")


def run_lifecycle() -> bool:
    return run_python_task(["lifecycle_manager.py"], timeout=600, label="LIFECYCLE")


def run_snapshot() -> bool:
    return run_python_task(["daily_snapshots.py"], timeout=300, label="SNAPSHOT")


def run_profile() -> bool:
    return run_python_task(["profile_insights.py", "7"], timeout=600, label="PROFILE")


def run_entity_dedup() -> bool:
    return run_python_task(["entity_dedup_scheduler.py"], timeout=300, label="DEDUP")


def run_persona_external_refresh() -> bool:
    script = (
        "import asyncio\n"
        "from graph import get_graph\n\n"
        "async def _run():\n"
        "    g = get_graph()\n"
        "    result = await g.refresh_persona_external(force=False)\n"
        "    print(result)\n\n"
        "asyncio.run(_run())\n"
    )
    return run_python_task(["-c", script], timeout=600, label="PERSONA-EXTERNAL")


def run_persona_external_refresh_with_retry(max_retries: int = 2, retry_interval_seconds: int = 600) -> bool:
    attempts = max(0, int(max_retries)) + 1
    for attempt in range(1, attempts + 1):
        if run_persona_external_refresh():
            return True
        if attempt < attempts:
            log(
                f"[PERSONA-EXTERNAL] Retry in {int(retry_interval_seconds / 60)} minutes "
                f"(attempt {attempt + 1}/{attempts})"
            )
            time.sleep(max(1, int(retry_interval_seconds)))
    return False


def main() -> None:
    log("=" * 60)
    log("MemOS Zeabur Scheduler Started")
    log("=" * 60)

    if not check_env():
        log("CRITICAL: Missing required environment variables")
        sys.exit(1)

    log("Schedule:")
    log("  - Extractor: Every 10 minutes")
    log("  - Compiler: Every 30 minutes")
    log("  - L1 Snapshot: Every day at 01:00")
    log("  - L2 Profile: Every Sunday at 03:00")
    log("  - Lifecycle: Every day at 02:00")
    log("  - Entity Dedup: Every day at 02:30")
    log("  - Persona External Refresh: Every day at 04:00 Asia/Shanghai")
    log("=" * 60)

    extractor_interval = 10 * 60
    compiler_interval = 30 * 60

    log("Running initial tasks...")
    run_extractor()
    time.sleep(2)
    run_compiler()

    now_local = datetime.now()
    now_cn = now_shanghai()

    last_extractor = time.time()
    last_compiler = time.time()
    last_lifecycle_date = now_local.strftime("%Y-%m-%d")
    last_snapshot_date = now_local.strftime("%Y-%m-%d")
    last_profile_week = now_local.isocalendar()[1]
    last_dedup_date = now_local.strftime("%Y-%m-%d")
    last_persona_external_date = now_cn.strftime("%Y-%m-%d")

    log("Entering main loop...")

    while True:
        now_ts = time.time()
        current_local = datetime.now()
        current_date = current_local.strftime("%Y-%m-%d")
        current_hour = current_local.hour
        current_week = current_local.isocalendar()[1]

        current_cn = now_shanghai()
        current_cn_date = current_cn.strftime("%Y-%m-%d")

        if now_ts - last_extractor >= extractor_interval:
            run_extractor()
            last_extractor = now_ts

        if now_ts - last_compiler >= compiler_interval:
            run_compiler()
            last_compiler = now_ts

        if current_date != last_snapshot_date and current_hour == 1:
            run_snapshot()
            last_snapshot_date = current_date

        if current_week != last_profile_week and current_local.weekday() == 6 and current_hour == 3:
            run_profile()
            last_profile_week = current_week

        if current_date != last_lifecycle_date and current_hour == 2:
            run_lifecycle()
            last_lifecycle_date = current_date

        if current_date != last_dedup_date and current_hour == 2 and current_local.minute >= 30:
            run_entity_dedup()
            last_dedup_date = current_date

        if current_cn_date != last_persona_external_date and current_cn.hour == 4:
            run_persona_external_refresh_with_retry(max_retries=2, retry_interval_seconds=10 * 60)
            last_persona_external_date = current_cn_date

        next_extractor = max(0, int((extractor_interval - (now_ts - last_extractor)) / 60))
        next_compiler = max(0, int((compiler_interval - (now_ts - last_compiler)) / 60))
        log(f"Next extractor: {next_extractor}m | Next compiler: {next_compiler}m")

        time.sleep(60)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log("Scheduler stopped by user")
    except Exception as exc:
        log(f"Fatal error: {exc}")
        sys.exit(1)
