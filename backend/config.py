"""Application configuration loaded from environment variables."""

import math
import os

from dotenv import load_dotenv

load_dotenv(override=False)

LLM_MODE = os.getenv("LLM_MODE", "fake")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_API_BASE_URL = os.getenv("LLM_API_BASE_URL", "")
LLM_MODEL = os.getenv("LLM_MODEL", "")
LLM_REASONING_EFFORT = os.getenv("LLM_REASONING_EFFORT", "")

LLM_PROFILE_LABEL = os.getenv("LLM_PROFILE_LABEL", "")

DATABASE_URL = os.getenv("DATABASE_URL", "")


def _parse_local_llm_enabled() -> bool:
    """Parse ``LOCAL_LLM_ENABLED`` with strict rules.

    * Not set → ``False``.
    * ``"true"`` (any case, with optional surrounding whitespace) → ``True``.
    * ``"false"`` (any case, with optional surrounding whitespace) → ``False``.
    * Empty string, ``"1"``, ``"0"``, ``"yes"``, ``"no"``, or any other
      value → ``ValueError``.
    """
    raw = os.getenv("LOCAL_LLM_ENABLED")
    if raw is None:
        return False
    lowered = raw.strip().lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    raise ValueError(
        "LOCAL_LLM_ENABLED must be 'true' or 'false' (case-insensitive), "
        f"got {raw!r}"
    )


LOCAL_LLM_ENABLED: bool = _parse_local_llm_enabled()

LOCAL_LLM_PROFILE_LABEL = os.getenv("LOCAL_LLM_PROFILE_LABEL", "")
LOCAL_LLM_API_KEY = os.getenv("LOCAL_LLM_API_KEY", "")
LOCAL_LLM_API_BASE_URL = os.getenv("LOCAL_LLM_API_BASE_URL", "")
LOCAL_LLM_MODEL = os.getenv("LOCAL_LLM_MODEL", "")
LOCAL_LLM_REASONING_EFFORT = os.getenv("LOCAL_LLM_REASONING_EFFORT", "")

PROGRAMMATIC_HISTORY_ENABLED = (
    os.getenv("PROGRAMMATIC_HISTORY_ENABLED", "false").strip().lower()
    == "true"
)
PROGRAMMATIC_HISTORY_PROFILE_ID = os.getenv(
    "PROGRAMMATIC_HISTORY_PROFILE_ID", ""
).strip()
PROGRAMMATIC_HISTORY_MODEL = os.getenv(
    "PROGRAMMATIC_HISTORY_MODEL", ""
).strip()

GENERAL_HISTORY_ENABLED = (
    os.getenv("GENERAL_HISTORY_ENABLED", "false").strip().lower()
    == "true"
)
GENERAL_HISTORY_PROFILE_ID = os.getenv(
    "GENERAL_HISTORY_PROFILE_ID", ""
).strip()
GENERAL_HISTORY_MODEL = os.getenv(
    "GENERAL_HISTORY_MODEL", ""
).strip()


def _positive_float_env(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a positive number") from exc
    if value <= 0:
        raise ValueError(f"{name} must be a positive number")
    return value


# Inactivity between response chunks, independent of connection setup.
LLM_READ_TIMEOUT_SECONDS = _positive_float_env("LLM_READ_TIMEOUT_SECONDS", 600.0)
if not math.isfinite(LLM_READ_TIMEOUT_SECONDS):
    raise ValueError("LLM_READ_TIMEOUT_SECONDS must be finite")

GENERAL_HISTORY_DECISION_TIMEOUT_SECONDS = _positive_float_env(
    "GENERAL_HISTORY_DECISION_TIMEOUT_SECONDS", 3.0
)
GENERAL_HISTORY_OVERALL_TIMEOUT_SECONDS = _positive_float_env(
    "GENERAL_HISTORY_OVERALL_TIMEOUT_SECONDS", 12.0
)

# Unset: the researcher chooses per new chat. An explicit setting locks the
# experiment on the server, including API calls made outside the browser.
MEMORY_MODE = os.getenv("MEMORY_MODE", "").strip().lower() or None
if MEMORY_MODE not in (None, "agent", "session", "disabled"):
    raise ValueError("MEMORY_MODE must be agent, session or disabled")
_admin_setting = os.getenv(
    "MEMORY_ADMIN_ENABLED", "false" if MEMORY_MODE else "true"
).strip().lower()
if _admin_setting not in ("true", "false"):
    raise ValueError("MEMORY_ADMIN_ENABLED must be true or false")
MEMORY_ADMIN_ENABLED = _admin_setting == "true"


def locked_learner_id() -> int | None:
    """One participant per experiment database, using the default learner."""
    return 1 if MEMORY_MODE == "agent" and not MEMORY_ADMIN_ENABLED else None


# Pin an earlier engine explicitly when reproducing a legacy study.
# Frozen per process. Changing revisions requires a separate research database.
TEACHING_EDIT_STAGE = os.getenv("TEACHING_EDIT_STAGE", "fields").strip().lower()
if TEACHING_EDIT_STAGE not in ("off", "trace", "write", "fields"):
    raise ValueError("TEACHING_EDIT_STAGE must be off, trace, write or fields")

# The candidate path depends on verified correction metadata.
TEACHING_DRAFT_STAGE = os.getenv("TEACHING_DRAFT_STAGE", "off").strip().lower()
if TEACHING_DRAFT_STAGE not in ("off", "fields", "full", "guarded", "applied", "current", "routed", "local", "aligned", "integrated"):
    raise ValueError("TEACHING_DRAFT_STAGE must be off, fields, full, guarded, applied, current, routed, local, aligned or integrated")

TEACHING_ENGINE = os.getenv("TEACHING_ENGINE", "v14-adaptive").strip().lower()
if TEACHING_ENGINE not in ("v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14-lite", "v14-adaptive"):
    raise ValueError("TEACHING_ENGINE must be v6, v7, v8, v9, v10, v11, v12, v13, v14-lite or v14-adaptive")

# Explicit study only: candidate action JSON is retained in the study DB.
VALIDATION_STUDY = os.getenv("TEACHING_VALIDATION_STUDY", "").strip().lower()
if VALIDATION_STUDY and VALIDATION_STUDY not in {
    "v11": {"full", "lean", "core"}, "v12": {"adaptive"}, "v13": {"adaptive"},
    "v14-lite": {"adaptive"}, "v14-adaptive": {"adaptive"},
}.get(TEACHING_ENGINE, set()):
    raise ValueError("Choose full/lean/core with v11 or adaptive with v12/v13/v14")
