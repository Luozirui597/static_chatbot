"""Private, optional research journal. Never used by retrieval or prompts."""
from __future__ import annotations

from contextlib import closing
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import re
import sqlite3
import stat
from time import monotonic

from backend import validation_trace
from backend.teaching_actions import _proposal

_LOG = logging.getLogger(__name__)
_ACTIONS = frozenset(("report", "apply", "infer", "ask", "gap", "ack", "hold", "safety", "clarify"))
_ROOT = os.getenv("TEACHING_AUDIT_DIR", "").strip()
_SUBJECT = os.getenv("TEACHING_PARTICIPANT_ID", "").strip()


def _initialize():
    if not _ROOT:
        return None
    root = Path(_ROOT)
    days = int(os.getenv("TEACHING_AUDIT_DAYS", "30"))
    if (not root.is_absolute() or not 1 <= days <= 3650
            or not re.fullmatch("[a-f0-9]{32}", _SUBJECT)):
        raise ValueError("Audit requires a private absolute directory, 32 hex participant ID and 1–3650 days.")
    if root.resolve().is_relative_to(Path(__file__).resolve().parents[1]):
        raise ValueError("Keep research data outside the application.")
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    meta = root.lstat()
    if not stat.S_ISDIR(meta.st_mode) or meta.st_uid != os.getuid() or meta.st_mode & 0o077:
        raise PermissionError("Use an owner-only audit directory.")
    path = root / "teaching-events.sqlite3"
    fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        info = os.fstat(fd)
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                or info.st_nlink != 1 or info.st_mode & 0o077):
            raise PermissionError("Use an owner-only audit database.")
    finally:
        os.close(fd)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS teaching_events(
            id INTEGER PRIMARY KEY, participant TEXT NOT NULL, created REAL NOT NULL,
            expires REAL NOT NULL, event TEXT NOT NULL, body TEXT NOT NULL)""")
        db.execute("CREATE INDEX IF NOT EXISTS audit_expiry ON teaching_events(expires)")
        db.execute("DELETE FROM teaching_events WHERE expires <= ?", (datetime.now(timezone.utc).timestamp(),))
    return path, days * 86400


_JOURNAL = _initialize()
# Only synthetic study data. Never add candidate prose to retrieval, logs or prompts.
_DETAILS = bool(_JOURNAL and os.getenv("TEACHING_AUDIT_SYNTHETIC") == "1")


def _redact(value):
    if isinstance(value, str):
        value = re.sub(r"(?i)(?:https?://|bearer\s+|sk-)[^\s]+|\S+@\S+|\b\d{9,}\b",
                       "[redacted]", value)
        return value[:4000]
    if isinstance(value, list):
        return [_redact(v) for v in value[:32]]
    if isinstance(value, dict):
        return {k: _redact(v) for k, v in value.items() if k in {
            "action", "intent", "kind", "evidence", "request", "qualifier", "purpose",
            "text", "value", "sources", "facts", "rule", "family", "items", "format",
            "binary", "no_infer", "no_ask", "update", "scope", "cite", "teaching",
            "retired", "replacement", "count", "style", "separator", "operation", "relation"}}
    return value


def _truncated(value):
    if isinstance(value, str):
        return len(value) > 4000
    if isinstance(value, list):
        return len(value) > 32 or any(_truncated(v) for v in value)
    if isinstance(value, dict):
        return any(_truncated(v) for v in value.values())
    return False


def begin(trace, strategy, version):
    trace.lookup["audit"] = dict(strategy=strategy, snapshot=version, stages={})
    trace.started = monotonic()
    if _DETAILS:
        trace.synthetic = {}
    write(trace, "input", trace.text)


def stage(trace, name, value=None):
    data = trace.lookup["audit"]
    data["stages"][name] = len(trace.attempts)
    if name == "candidate" and isinstance(value, str):
        action = (_proposal(value) or {}).get("action")
        data["candidate_action"] = action if action in _ACTIONS else "invalid"
    if hasattr(trace, "synthetic"):
        detail = value
        if name in ("candidate", "repair"):
            detail = _proposal(value) if isinstance(value, str) else None
        try:
            clean = _redact(detail)
            entry = dict(elapsed_ms=round((monotonic() - trace.started) * 1000),
                         candidate=clean, altered=clean != detail)
            if name in ("candidate", "repair"):
                entry.update(parsed=detail is not None,
                             truncated=_truncated(detail),
                             response_chars=len(value) if isinstance(value, str) else None)
            trace.synthetic[name] = entry
        except Exception:
            trace.synthetic[name] = {"unavailable": True}


def write(trace, event, text=None):
    if trace is None or "audit" not in trace.lookup or not _JOURNAL:
        return
    try:
        path, ttl = _JOURNAL
        now = datetime.now(timezone.utc).timestamp()
        a = trace.lookup
        checks = a.get("validation", {})
        proof = a.get("proof", {})
        change = a.get("revision", {})
        usage = [x.get("usage") or {} for x in trace.attempts]
        record = dict(
            **a["audit"], session=trace.session, message=trace.message, agent=a.get("agent_id"),
            memory=a.get("memory_mode"), engine=a.get("engine"), text=text,
            projected_messages=a.get("projected_ids", []), risk=a.get("risk"),
            answer_route=checks.get("route"), outcome=checks.get("outcome"),
            reason=checks.get("hold_reason"), proof_status=proof.get("status"),
            proof_spans=proof.get("spans"), update=change.get("status"),
            target=change.get("target", change.get("previous")), repair=a.get("repair_stage"),
            language=a.get("language", {}).get("target"), display=a.get("display"),
            elapsed_ms=round((monotonic() - trace.started)*1000), calls=len(usage),
            known_tokens=sum(x.get("total_tokens") or 0 for x in usage),
            unknown_usage=sum(x.get("total_tokens") is None for x in usage),
            statuses=[x.get("status") for x in trace.attempts])
        if hasattr(trace, "synthetic"):
            validation_trace.finish(trace, event)
            record["synthetic"] = trace.synthetic
            record["lock_wait"] = a.get("lock_wait")
            record["attempts"] = trace.attempts
        with closing(sqlite3.connect(path, timeout=1)) as db, db:
            db.execute("DELETE FROM teaching_events WHERE expires <= ?", (now,))
            db.execute("""INSERT INTO teaching_events(participant,created,expires,event,body)
                       VALUES(?,?,?,?,?)""",
                       (_SUBJECT, now, now + ttl, event, json.dumps(record, ensure_ascii=False)))
    except (OSError, sqlite3.Error, TypeError, ValueError):
        # A journal outage must never trigger resubmission of a committed turn.
        _LOG.error("teaching_audit_failed event=%s message_id=%s", event, trace.message)
