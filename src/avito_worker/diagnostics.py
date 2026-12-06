"""Explicit, offline checks. Does not create or migrate a database."""

import sqlite3
import tempfile
from contextlib import closing

from avito_worker.config import Settings


def doctor(settings: Settings) -> tuple[dict, int]:
    report = {"network_used": False, "timezone": settings.timezone, "checks": {}}
    checks = report["checks"]
    checks["configuration"] = "ok"
    try:
        settings.data_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        with tempfile.TemporaryFile(dir=settings.data_dir) as probe:
            probe.write(b"probe")
            probe.flush()
        checks["storage"] = "ok"
    except OSError:
        checks["storage"] = "unavailable"
    database = settings.data_dir / "app.sqlite3"
    if not database.exists():
        checks["database_schema"] = "not_initialized"
    else:
        try:
            with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as conn:
                row = conn.execute("SELECT MAX(version) FROM schema_migrations").fetchone()
                checks["database_schema"] = row[0] if row else None
        except sqlite3.Error:
            checks["database_schema"] = "invalid"
    try:
        settings.validate_bot_credentials()
        checks["bot_credentials"] = "configured_not_verified"
    except ValueError:
        checks["bot_credentials"] = "missing_or_invalid"
    failed = checks["storage"] != "ok" or checks["database_schema"] == "invalid"
    report["status"] = "error" if failed else "ok"
    return report, 1 if failed else 0
