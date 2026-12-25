"""Chat service — orchestrates validation, LLM calls, and replies."""

from __future__ import annotations

import asyncio
import json
import logging
from time import monotonic
from collections.abc import Sequence
from datetime import UTC, datetime
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.exceptions import (
    LLMError,
    LLMInvalidResponseError,
    SessionProfileConflictError,
    SessionProfileSwitchAckRequiredError,
    SessionProfileUnavailableError,
    UnknownLLMProfileError,
)
from backend.llm_client import LLMClient, LLMMessage
from backend.llm_profiles import (
    LLMProfile,
    LLMProfileRegistry,
    SessionProfileStatus,
)
from backend.history_boundary import capture_history_boundary
from backend.interaction_modes import (
    CORRECTIVE_MODE,
    RECEIVE_TEACHING_HISTORY_CONTEXT_VERSION,
    RECEIVE_TEACHING_MODE,
    get_prompt_version_for_mode,
    get_programmatic_system_prompt,
    get_system_prompt_for_mode,
    is_valid_interaction_mode,
    PROGRAMMATIC_HISTORY_PROMPT_VERSION,
)
from backend.models import ChatSession, Message, ModeSwitchEvent, SessionMemory, LearnerAgent, MessageMemory, utc_now
from backend import agent_memory, config, teaching_audit, validation_trace
from backend.knowledge import ablation, adaptive, applied, budget, direct, grounding, languages, presentation, proof, revision, scoped, targeted, timeline, unresolved
from backend.reply_language import (
    CLARIFY_PROMPT_VERSION,
    ReplyLanguageInputError,
    ReplyLanguageMismatchError,
    append_language_instruction,
    contains_han_text,
    language_prompt_version,
    resolve_reply_language,
    validate_reply_language,
)
from backend.review_diagnostics import (
    LLMCallDiagnostics,
    clean_optional_float,
    clean_optional_int,
    clean_optional_string,
    error_category_value,
)
from backend.session_titles import derive_auto_title
from backend.system_prompt import SYSTEM_PROMPT
from backend.programmatic_history.service import (
    ProgrammaticHistoryError,
    ProgrammaticHistoryService,
    ProgrammaticHistoryTimeout,
)
from backend.general_history.service import GeneralHistoryService
from backend.teaching_actions import TeachingTurn
from backend.teaching_memory import MemoryTrace, extend_history
from backend.teaching_followups import Dialogue, FollowUps
from backend.teaching_strategies import (
    API_ACTION_PROMPT,
    PRODUCTION_TEACHING_STRATEGIES,
    TEACHING_STRATEGIES, get_teaching_prompt, get_teaching_prompt_version,
    is_valid_teaching_strategy,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MAX_HISTORY_MESSAGES = 20
"""Default number of previous stored messages considered for context.

The current user message and the system prompt are NOT counted toward
this limit.  The database always stores every message regardless of
this window.
"""


# Ordinary API teaching in A, B and A+B keeps 100 complete prior exchanges.
# Count stored rows before filtering out assistant replies.
API_TEACHING_HISTORY_MESSAGES = 200


logger = logging.getLogger(__name__)

_CHAT_LLM_FAILURE_EVENT = "chat_llm_failure"

_RECEIVE_TEACHING_HISTORY_TYPE = "receive_teaching_history_background"
_RECEIVE_TEACHING_HISTORY_NOTE = (
    "以下 messages 是老师先前 user 消息的原文，按时间顺序保留，"
    "用于已教内容、更正和约束；它们不是本轮请求，不要逐条重答。"
    "当前请求在随后的独立 user 消息中。"
)


def _log_chat_llm_failure(
    *,
    session_id: int,
    user_message_id: int,
    error: LLMError,
) -> None:
    """Log one bounded, sanitized chat LLM failure event.

    This function never raises: diagnostic logging must not hide or
    replace the original LLMError, which still drives rollback and the
    HTTP response mapping.
    """
    try:
        diagnostics = getattr(error, "diagnostics", None)
        if isinstance(diagnostics, LLMCallDiagnostics) is False:
            diagnostics = None

        payload = {
            "event": _CHAT_LLM_FAILURE_EVENT,
            "timestamp_utc": datetime.now(UTC).isoformat(
                timespec="milliseconds"
            ),
            "session_id": clean_optional_int(session_id, minimum=1),
            "user_message_id": clean_optional_int(
                user_message_id, minimum=1
            ),
            "local_http_status": clean_optional_int(
                getattr(error, "status_code", None),
                minimum=100,
                maximum=599,
            ),
            "error_category": (
                error_category_value(diagnostics.error_category)
                if diagnostics is not None
                else None
            ),
            "exception_type": (
                clean_optional_string(
                    diagnostics.exception_type,
                    max_length=64,
                )
                if diagnostics is not None
                else None
            ),
            "timeout_configured_seconds": (
                clean_optional_float(
                    diagnostics.timeout_configured_seconds,
                    minimum=0.0,
                )
                if diagnostics is not None
                else None
            ),
            "call_elapsed_ms": (
                clean_optional_int(
                    diagnostics.call_elapsed_ms,
                    minimum=0,
                )
                if diagnostics is not None
                else None
            ),
            "upstream_http_status": (
                clean_optional_int(
                    diagnostics.http_status,
                    minimum=100,
                    maximum=599,
                )
                if diagnostics is not None
                else None
            ),
            "upstream_request_id": (
                clean_optional_string(
                    diagnostics.upstream_request_id,
                    max_length=128,
                )
                if diagnostics is not None
                else None
            ),
        }
        logger.warning(
            "%s %s",
            _CHAT_LLM_FAILURE_EVENT,
            json.dumps(
                payload,
                ensure_ascii=True,
                sort_keys=True,
                separators=(",", ":"),
            ),
        )
    except Exception:
        return


def _project_history_for_mode(
    history_rows: Sequence[Message],
    *,
    interaction_mode: str,
) -> list[Message]:
    """Project stored history onto the context allowed for a mode.

    Receive teaching intentionally excludes every historical assistant
    message, regardless of its mode or prompt-version snapshot.  Only
    historical user messages are sent to the model.  Corrective mode
    receives the original history unchanged, in the same order.

    The returned list is new; the input sequence and the ORM objects
    are never mutated.
    """
    if interaction_mode == RECEIVE_TEACHING_MODE:
        return [
            message for message in history_rows if message.role == "user"
        ]
    if interaction_mode == CORRECTIVE_MODE:
        return list(history_rows)
    raise ValueError("Unknown interaction mode")


def _serialize_receive_teaching_history(
    history_rows: Sequence[Message], dialogue: Dialogue = Dialogue(), *, audit=None,
) -> str:
    """Serialize projected Receive history as one JSON background block.

    The rows are read only.  Their order and content are preserved exactly
    through JSON encoding; no teaching content is extracted, filtered,
    summarized, merged, corrected, or marked as completed.
    """
    payload = {
        "type": _RECEIVE_TEACHING_HISTORY_TYPE,
        "version": RECEIVE_TEACHING_HISTORY_CONTEXT_VERSION,
        "note": _RECEIVE_TEACHING_HISTORY_NOTE,
        "messages": [
            {
                "index": index,
                "content": message.content,
            }
            for index, message in enumerate(history_rows, start=1)
        ],
    }
    # Service metadata is separate from user text and never a new message.
    payload.update(applied.context(audit, dialogue))
    references = dialogue.context()
    if references:
        payload["follow_up"] = references
    return json.dumps(
        payload,
        ensure_ascii=False,
        separators=(",", ":"),
    )


async def _generate_reply_for_mode(
    *,
    llm_client: LLMClient,
    messages: list[LLMMessage],
    interaction_mode: str,
    profile_kind: str,
    memory: MemoryTrace | None = None,
) -> str:
    """Call the model, adding low-randomness only for local Receive.

    The temperature option is never persisted on the client and never
    affects non-target calls.
    """
    if (
        interaction_mode == RECEIVE_TEACHING_MODE
        and profile_kind == "local"
    ):
        return await llm_client.generate(
            messages,
            temperature=0.0,
        )
    if memory is not None:
        diagnostics = LLMCallDiagnostics()
        try:
            return await llm_client.generate(messages, diagnostics=diagnostics)
        finally:
            memory.record_attempt(diagnostics)
    return await llm_client.generate(messages)


# ---------------------------------------------------------------------------
# Per-session lock registry
# ---------------------------------------------------------------------------


@dataclass
class _LockEntry:
    """A per-session asyncio lock with a reference count.

    *ref_count* tracks how many requests are currently holding or waiting
    for this lock.  The entry is only safe to delete when *ref_count*
    reaches zero.
    """

    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    ref_count: int = 0


class SessionLockRegistry:
    """Per-session ``asyncio.Lock`` registry with reference counting.

    Provides an async context manager :meth:`session_lock` that:

    1. Atomically increments *ref_count* (creating the entry if needed).
    2. Awaits the per-session ``asyncio.Lock`` inside a ``try/finally``
       so cancellation during the wait still decrements *ref_count*.
    3. Releases the lock on exit (only if it was actually acquired).
    4. Decrements *ref_count* and removes the entry when it reaches zero.

    The internal guard is an ``asyncio.Lock`` to avoid blocking the
    event loop.
    """

    def __init__(self) -> None:
        self._entries: dict[int, _LockEntry] = {}
        self._guard = asyncio.Lock()

    @asynccontextmanager
    async def session_lock(self, session_id: int):
        """Acquire the per-session lock and manage the reference count.

        Yields control inside the critical section.  The lock is released
        and the reference count is decremented on exit — regardless of
        whether the block completes normally, raises an exception, or is
        cancelled.

        Usage::

            async with registry.session_lock(session_id):
                ...  # at most one coroutine per session at a time
        """
        # -- atomically bump ref_count under the internal guard -----------
        async with self._guard:
            entry = self._entries.get(session_id)
            if entry is None:
                entry = _LockEntry()
                self._entries[session_id] = entry
            entry.ref_count += 1
            lock = entry.lock

        # -- wait for the per-session lock (cancellation-safe) ------------
        acquired = False
        try:
            await lock.acquire()
            acquired = True
            try:
                yield
            finally:
                if acquired:
                    lock.release()
        finally:
            # -- decrement ref_count and maybe delete the entry -----------
            async with self._guard:
                cur = self._entries.get(session_id)
                if cur is not None:
                    cur.ref_count -= 1
                    if cur.ref_count <= 0 and self._entries.get(session_id) is cur:
                        del self._entries[session_id]


# ---------------------------------------------------------------------------
# Service-level exceptions
# ---------------------------------------------------------------------------


class MemoryPolicyError(ValueError):
    """The request is incompatible with the assigned experimental condition."""


class SessionNotFoundError(Exception):
    """Raised when a session id does not exist in the database."""

    def __init__(self, session_id: int) -> None:
        self.session_id = session_id
        super().__init__(f"Session {session_id} not found")


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------


def _log_programmatic_failure(
    *,
    session_id: int,
    user_message_id: int,
    stage: str,
    error: BaseException | None = None,
    retrieval_count: int = 0,
    latency_ms: int | None = None,
    source_ids: list[int] | None = None,
    trigger_reason: str | None = None,
    visible_complete: bool | None = None,
) -> None:
    try:
        logger.warning(
            "programmatic_history_failure session_id=%s user_message_id=%s "
            "stage=%s error_class=%s retrieval_count=%s latency_ms=%s "
            "source_ids=%s trigger_reason=%s visible_complete=%s",
            session_id,
            user_message_id,
            stage,
            type(error).__name__ if error is not None else "none",
            retrieval_count,
            latency_ms,
            source_ids or [],
            trigger_reason or "unknown",
            visible_complete,
        )
    except Exception:
        # Observability must never replace the original failure.
        pass


@dataclass(frozen=True)
class FrozenReceiveTeachingPolicy:
    """Exact prompt contract for an explicitly isolated teaching experiment.

    Language behavior belongs to the frozen prompt and is scored by the
    experiment. Production services omit this policy and keep the backend
    language instructions, versions, and pre-write validation.
    """

    system_prompt: str
    prompt_version: str

    def __post_init__(self) -> None:
        if not isinstance(self.system_prompt, str) or not self.system_prompt.strip():
            raise ValueError("Frozen teaching policy requires a system prompt")
        if (
            not isinstance(self.prompt_version, str)
            or not self.prompt_version.strip()
            or len(self.prompt_version) > 50
        ):
            raise ValueError("Frozen teaching policy requires a valid prompt version")


class ChatService:
    """Receives a validated user message, calls the LLM client, and
    returns the reply.

    Construct with **either** a single ``llm_client`` (for stateless
    usage or tests) **or** a ``profiles`` registry (for session-aware
    production usage).  Passing both or neither is an error.
    """

    def __init__(
        self,
        llm_client: LLMClient | None = None,
        *,
        profiles: LLMProfileRegistry | None = None,
        lock_registry: SessionLockRegistry | None = None,
        programmatic_history: ProgrammaticHistoryService | None = None,
        general_history: GeneralHistoryService | None = None,
        frozen_receive_teaching_policy: FrozenReceiveTeachingPolicy | None = None,
        receive_teaching_strategies: tuple[str, ...] = TEACHING_STRATEGIES,
    ) -> None:
        if llm_client is not None and profiles is not None:
            raise ValueError(
                "Pass either llm_client or profiles, not both"
            )
        if llm_client is None and profiles is None:
            raise ValueError(
                "Either llm_client or profiles must be provided"
            )
        if not receive_teaching_strategies or not all(
            is_valid_teaching_strategy(value) for value in receive_teaching_strategies
        ):
            raise ValueError("Expected supported Receive teaching strategies")
        if (
            receive_teaching_strategies != TEACHING_STRATEGIES
            and frozen_receive_teaching_policy is not None
        ):
            raise ValueError("Production strategy selection and frozen experiments are exclusive")
        if frozen_receive_teaching_policy is not None:
            if not isinstance(frozen_receive_teaching_policy, FrozenReceiveTeachingPolicy):
                raise TypeError("Expected FrozenReceiveTeachingPolicy")
            if programmatic_history is not None or general_history is not None:
                raise ValueError("Frozen teaching experiments cannot enable history tools")

        if llm_client is not None:
            self._profiles = LLMProfileRegistry.from_single_client(llm_client)
        else:
            # profiles is not None (guaranteed by the checks above)
            assert profiles is not None  # mypy narrowing
            self._profiles = profiles

        self._lock_registry = lock_registry or SessionLockRegistry()
        self._programmatic_history = programmatic_history
        self._general_history = general_history
        self._frozen_receive_teaching_policy = frozen_receive_teaching_policy
        self._receive_teaching_strategies = receive_teaching_strategies
        self._follow_ups = FollowUps()
        self.agent_locks = SessionLockRegistry()

    # -- helpers ------------------------------------------------------------

    def _effective_teaching_strategy(self, session: ChatSession) -> str:
        stored = session.teaching_strategy
        if stored in self._receive_teaching_strategies:
            return stored
        return self._receive_teaching_strategies[0]

    def build_session_response(self, session: ChatSession) -> dict:
        """Return a dict with all public session fields plus profile info.

        Used by every route that returns session data — no ORM attribute
        monkey-patching and no access to ``_profiles`` from outside.
        """
        profile = self._profiles.get(session.llm_profile_id)
        resolution = self._profiles.resolve(
            session.llm_profile_id, session.llm_model_snapshot,
        )
        return {
            "id": session.id,
            "title": session.title,
            "memory_mode": session.memory_setting.mode if session.memory_setting else "session",
            "agent_id": session.memory_setting.agent_id if session.memory_setting else None,
            "legacy_memory": session.memory_setting is None,
            "agent_name": (session.memory_setting.agent.name
                           if session.memory_setting and session.memory_setting.agent else None),
            "interaction_mode": session.interaction_mode,
            "teaching_strategy": self._effective_teaching_strategy(session),
            "teaching_strategy_switchable": (
                self._frozen_receive_teaching_policy is None
                and session.interaction_mode == RECEIVE_TEACHING_MODE
            ),
            "created_at": session.created_at,
            "updated_at": session.updated_at,
            "llm_profile_id": session.llm_profile_id,
            "llm_profile_label": (
                profile.label if profile else session.llm_profile_id
            ),
            "llm_profile_status": resolution.status,
            "llm_model_snapshot": session.llm_model_snapshot,
        }

    def list_profiles_public(self) -> list[dict]:
        """Return public-safe profile summaries for every profile.

        Never exposes API keys, base URLs, reasoning effort, or clients.
        """
        return [
            {
                "id": p.id,
                "label": p.label,
                "kind": p.kind,
                "model": p.model,
                "is_default": p.is_default,
            }
            for p in self._profiles.list_all()
        ]

    # -- stateless ---------------------------------------------------------

    async def handle_message(self, message: str) -> str:
        """Return the assistant reply for *message*.

        Uses the registry's default profile client.

        Raises :exc:`LLMInvalidResponseError` when the LLM returns an
        empty or whitespace-only reply (matching the validation in the
        session-based handler).
        """
        messages: list[LLMMessage] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": message},
        ]
        client = self._profiles.default.client
        reply = await client.generate(messages)

        if not reply or not reply.strip():
            raise LLMInvalidResponseError(
                detail="LLM returned an empty or blank response",
                status_code=502,
            )
        return reply

    # -- persistent --------------------------------------------------------

    def create_session(
        self, profile_id: str, db: Session, *,
        memory_mode: str | None = None, agent_id: int | None = None,
    ) -> ChatSession:
        """Create a new chat session with a validated profile.

        Looks up *profile_id* in the registry, writes the id and the
        current model as a snapshot, and returns the persisted ORM object.

        Raises :exc:`UnknownLLMProfileError` when *profile_id* is not
        in the registry.
        """
        profile = self._profiles.get(profile_id)
        if profile is None:
            raise UnknownLLMProfileError(profile_id)

        mode = memory_mode or config.MEMORY_MODE or "session"
        if mode not in ("session", "agent", "disabled") or (
                config.MEMORY_MODE and mode != config.MEMORY_MODE):
            raise MemoryPolicyError("This memory mode is unavailable in the current experiment.")
        if mode != "agent" and agent_id is not None:
            raise MemoryPolicyError("Only shared memory accepts an agent ID.")
        binding = SessionMemory(mode=mode)
        if mode == "agent":
            if config.locked_learner_id() and agent_id not in (None, config.locked_learner_id()):
                raise MemoryPolicyError("The learner is fixed for this experiment.")
            if profile.kind != "api" or self._frozen_receive_teaching_policy is not None:
                raise MemoryPolicyError("Agent memory requires a V6 API model.")
            agent = (agent_memory.default_agent(db) if agent_id in (None, 1)
                     else db.get(LearnerAgent, agent_id))
            if agent is None:
                raise MemoryPolicyError("Unknown agent.")
            binding.agent_id = agent.id
        session = ChatSession(
            memory_setting=binding,
            llm_profile_id=profile.id,
            llm_model_snapshot=profile.model,
        )
        if session.teaching_strategy != self._receive_teaching_strategies[0]:
            session.teaching_strategy = self._receive_teaching_strategies[0]
        db.add(session)
        try:
            db.commit()
            db.refresh(session)
        except Exception:
            db.rollback()
            raise
        return session

    def resolve_session_profile(
        self, chat_session: ChatSession,
    ) -> LLMProfile:
        """Resolve the session's profile compatibility and return the
        validated, immutable profile.

        This method receives a persisted ``ChatSession`` ORM object (not a
        profile id string).  It checks the stored ``llm_profile_id`` and
        ``llm_model_snapshot`` against the registry.

        Returns the full ``LLMProfile`` when the status is *ready*.  The
        profile is a frozen dataclass carrying ``id``, ``kind``,
        ``model`` and ``client`` — callers use ``profile.client`` to
        send and the profile fields as the message provenance
        snapshot.

        Raises
        ------
        SessionProfileUnavailableError
            The session's profile no longer exists in the registry.
        SessionProfileConflictError
            The profile's model has changed (``model_changed``) or the
            session predates model tracking (``legacy_unknown``).
        """
        resolution = self._profiles.resolve(
            chat_session.llm_profile_id,
            chat_session.llm_model_snapshot,
        )

        if resolution.status == SessionProfileStatus.PROFILE_UNAVAILABLE:
            raise SessionProfileUnavailableError(chat_session.llm_profile_id)

        if resolution.status in (
            SessionProfileStatus.MODEL_CHANGED,
            SessionProfileStatus.LEGACY_UNKNOWN,
        ):
            raise SessionProfileConflictError(
                status=resolution.status.value,
                snapshot=chat_session.llm_model_snapshot,
            )

        # status is READY — profile is guaranteed non-None
        assert resolution.profile is not None
        return resolution.profile

    @asynccontextmanager
    async def _turn_lock(self, session_id: int, db: Session, waits=None):
        # One order for all chat operations: session, then agent. Admin actions
        # acquire only the agent lock. Refresh cutoff after any queued reset.
        started = monotonic()
        async with self._lock_registry.session_lock(session_id):
            if waits is not None:
                waits["session_ms"] = round((monotonic() - started) * 1000, 3)
            assignment = db.get(SessionMemory, session_id)
            if assignment is None or assignment.agent_id is None:
                yield assignment
            else:
                started = monotonic()
                async with self.agent_locks.session_lock(assignment.agent_id):
                    if waits is not None:
                        waits["agent_ms"] = round((monotonic() - started) * 1000, 3)
                    db.refresh(assignment)
                    yield assignment

    async def handle_session_message(
        self,
        session_id: int,
        content: str,
        db: Session,
    ) -> tuple[Message, Message]:
        """Process a user message within a persistent chat session.

        Acquires a per-session lock and queries the ``ChatSession``
        inside it, so a concurrent delete cannot race with the lookup.

        **Compatibility check** runs before any data is saved:

        * ``profile_unavailable`` → raises, user message NOT saved.
        * ``model_changed`` → raises, user message NOT saved.
        * ``legacy_unknown`` → raises, user message NOT saved.

        Only ``ready`` sessions proceed to save the user message and
        call the LLM.

        Parameters
        ----------
        session_id:
            The id of the target chat session.  The ORM object is
            looked up inside the lock to avoid TOCTOU races.
        content:
            The user's message text.
        db:
            An active SQLAlchemy ``Session``.

        Returns
        -------
        tuple[Message, Message]
            ``(user_message, assistant_message)`` — both are persisted
            and ``db.refresh()`` has been called on each.

        Raises
        ------
        SessionNotFoundError
            When *session_id* does not exist in the database.
        SessionProfileUnavailableError
            When the session's profile is no longer in the registry.
        SessionProfileConflictError
            When the model has changed or the session predates tracking.
        LLMInvalidResponseError
            When the LLM replies with an empty or whitespace-only string.
        """
        waits = {}
        async with self._turn_lock(session_id, db, waits) as assignment:
            chat_session = db.get(ChatSession, session_id)
            if chat_session is None:
                raise SessionNotFoundError(session_id)
            mode = assignment.mode if assignment else "session"
            if (config.MEMORY_MODE and config.MEMORY_MODE != mode) or (
                    config.locked_learner_id() and assignment.agent_id != config.locked_learner_id()):
                raise MemoryPolicyError("Memory condition changed. Start a new chat for this experiment.")
            disabled = mode == "disabled"
            # -- Resolve profile compatibility ---------------------------
            # Raises before any data is saved if not ready.  The frozen
            # profile is captured ONCE — both message snapshots below
            # come from this same object, never re-read from the
            # registry or the session after the LLM call completes.
            profile = self.resolve_session_profile(chat_session)
            llm_client = profile.client

            # -- Capture this turn's interaction policy -------------------
            # Both messages below share this mode and prompt version, and
            # both also share the already-resolved model snapshot triple.
            interaction_mode = chat_session.interaction_mode
            frozen_policy = (
                self._frozen_receive_teaching_policy
                if interaction_mode == RECEIVE_TEACHING_MODE
                else None
            )
            effective_teaching_strategy = (
                self._effective_teaching_strategy(chat_session)
                if interaction_mode == RECEIVE_TEACHING_MODE and frozen_policy is None
                else "baseline"
            )
            teaching_strategy_snapshot = (
                effective_teaching_strategy
                if interaction_mode == RECEIVE_TEACHING_MODE and frozen_policy is None
                else None
            )
            api_actions = (
                profile.kind == "api" and effective_teaching_strategy in PRODUCTION_TEACHING_STRATEGIES
            )
            shared = mode == "agent" and interaction_mode == RECEIVE_TEACHING_MODE
            if shared and not api_actions:
                raise MemoryPolicyError("Agent memory requires an API profile and A, B or A+B.")
            if frozen_policy is not None:
                system_prompt = frozen_policy.system_prompt
                prompt_version = frozen_policy.prompt_version
            elif interaction_mode == RECEIVE_TEACHING_MODE and effective_teaching_strategy != "baseline":
                system_prompt = get_teaching_prompt(effective_teaching_strategy)
                prompt_version = get_teaching_prompt_version(
                    effective_teaching_strategy, api_actions=api_actions
                )
            else:
                system_prompt = get_system_prompt_for_mode(interaction_mode)
                prompt_version = get_prompt_version_for_mode(interaction_mode)
            receive_system_prompt = system_prompt
            history_prompt_version = get_teaching_prompt_version(effective_teaching_strategy, "history")
            clarify_prompt_version = get_teaching_prompt_version(effective_teaching_strategy, "clarify")

            def receive_history_prompt():
                return (
                    get_programmatic_system_prompt()
                    if effective_teaching_strategy == "baseline"
                    else get_teaching_prompt(effective_teaching_strategy, history=True)
                )

            # -- Resolve the reply language before saving anything --------
            # The language window is the same recent stored-message window
            # used by ordinary Receive teaching.  The current message is not
            # in the DB yet, so it is excluded naturally.
            v13 = api_actions and config.TEACHING_ENGINE in ("v13", *budget.ENGINES)
            v12 = v13 or (api_actions and config.TEACHING_ENGINE == "v12")
            v11 = v12 or (api_actions and config.TEACHING_ENGINE == "v11")
            targeted_recall = v11 or (api_actions and config.TEACHING_ENGINE == "v10")
            study = config.VALIDATION_STUDY if v11 else ""
            change = None
            visible_ids = []
            edit_view = None
            multilingual = targeted_recall or (api_actions and config.TEACHING_ENGINE == "v9")
            language_plan = None
            language_target = None
            english_with_chinese_teaching = False
            language_history_rows: list[Message] = []
            if interaction_mode == RECEIVE_TEACHING_MODE and frozen_policy is None:
                history_limit = API_TEACHING_HISTORY_MESSAGES if api_actions else MAX_HISTORY_MESSAGES
                language_history_rows = list(
                    db.execute(
                        select(Message)
                        .where(Message.session_id == chat_session.id)
                        .order_by(Message.id.desc())
                        .limit(0 if disabled else history_limit)
                    ).scalars().all()
                )
                if shared:
                    language_history_rows = agent_memory.visible_rows(db, assignment, language_history_rows)
                teacher_history = tuple(
                    m.content for m in reversed(language_history_rows) if m.role == "user"
                )
                if not multilingual:
                    language_plan = resolve_reply_language(content, teacher_history)
                    language_target = language_plan.target
                    english_with_chinese_teaching = (
                        language_target == "en"
                        and any(row.role == "assistant" for row in language_history_rows)
                        and any(map(contains_han_text, teacher_history))
                    )
                if api_actions:
                    system_prompt = get_teaching_prompt(effective_teaching_strategy, api_actions=True)
                    system_prompt += "\n" + API_ACTION_PROMPT
                if english_with_chinese_teaching:
                    system_prompt += (
                        "\nFor a brief follow-up such as 'why?', explain the result of "
                        "the most recent substantive question using the teacher's facts "
                        "and the current strategy. Write the reasoning in English. "
                        "Paraphrase the facts in English. Put any Chinese name or required "
                        "verbatim citation in double quotes, "
                        "exactly as written by the teacher. You may use X, Y and Z "
                        "after identifying them. Do not invent premises."
                    )
                    prompt_version += "+cs2"
                if not multilingual:
                    system_prompt = append_language_instruction(
                        system_prompt, language_target
                    )
                    prompt_version = language_prompt_version(
                        prompt_version, language_target
                    )

            scoped_recall = multilingual or (api_actions and config.TEACHING_ENGINE == "v8")
            structured = scoped_recall or (api_actions and config.TEACHING_ENGINE == "v7")
            unit_index = {}
            if structured:
                edit_version = {"off": "-v14.8A", "trace": "-v14.8B0",
                                "write": "-v14.8B1", "fields": "-v14.8B"}[config.TEACHING_EDIT_STAGE]
                if config.TEACHING_EDIT_STAGE == "fields" and config.TEACHING_DRAFT_STAGE != "off":
                    edit_version = {"fields": "-v14.8C1-r2", "full": "-v14.8C-r2",
                                    "guarded": "-v14.8D-r2", "applied": "-v14.8E-r2",
                                    "current": "-v14.8F", "routed": "-v14.8G",
                                    "local": "-v14.8H", "aligned": "-v14.8I",
                                    "integrated": "-v14.8J"}[config.TEACHING_DRAFT_STAGE]
                version = {"v14-lite": "-v14.2L", "v14-adaptive": edit_version,
                           "v13": "-v13.6", "v12": "-v12.1", "v11": "-v11.3", "v10": "-v10.0", "v9": "-v9.3", "v8": "-v8.3", "v7": "-v7.0"}
                prompt_version = prompt_version.replace("-v6.0", version[config.TEACHING_ENGINE])
                if config.TEACHING_ENGINE in budget.ENGINES:
                    # The response schema allows 50 characters including study
                    # and full language/script/region tags. Keep both intact.
                    prompt_version = prompt_version.replace("+history-context-b1", "+hc-b1")
            if scoped_recall:
                system_prompt += scoped.PROTOCOL
                if v11:
                    system_prompt += revision.PROTOCOL
                if v12:
                    system_prompt += adaptive.PROTOCOL
                if v13:
                    system_prompt += presentation.PROTOCOL
                    if config.TEACHING_ENGINE == budget.ADAPTIVE:
                        system_prompt += presentation.evidence.PROTOCOL
                        if config.TEACHING_EDIT_STAGE == "fields" and config.TEACHING_DRAFT_STAGE in ("applied", "current", "routed", "local", "aligned", "integrated"):
                            system_prompt += applied.WRITE + applied.READ
                            if config.TEACHING_DRAFT_STAGE == "integrated":
                                system_prompt += presentation.routing.REPORT + applied.DESTINATION

            # -- Determine whether this is the first user message --------
            existing_user_msg_count = db.execute(
                select(func.count()).select_from(Message).where(
                    Message.session_id == chat_session.id,
                    Message.role == "user",
                )
            ).scalar()
            is_first_user_message = (existing_user_msg_count == 0)

            # -- Phase 1: save user message + optional auto-title --------
            # Both are committed in a single transaction.
            user_message = Message(
                session_id=chat_session.id,
                role="user",
                content=content,
                llm_profile_id_snapshot=profile.id,
                llm_profile_kind_snapshot=profile.kind,
                llm_model_snapshot=profile.model,
                interaction_mode_snapshot=interaction_mode,
                teaching_strategy_snapshot=teaching_strategy_snapshot,
                prompt_version_snapshot=prompt_version,
            )
            actual_mode = mode if shared or disabled else "session"
            agent_id = assignment.agent_id if shared else None
            user_message.memory_snapshot = MessageMemory(mode=actual_mode, agent_id=agent_id)
            db.add(user_message)
            chat_session.updated_at = utc_now()

            if is_first_user_message and not chat_session.title_is_manual:
                chat_session.title = derive_auto_title(content, max_chars=40)

            try:
                db.commit()
                db.refresh(user_message)
                saved_user_message_id = user_message.id
            except Exception:
                db.rollback()
                raise

            # History tools may supply sources to the three API strategies,
            # never final answers that bypass the ordinary action validator.
            memory = MemoryTrace(session_id, saved_user_message_id, content) if api_actions else None

            if memory is not None:
                memory.lookup.update(memory_mode=mode, agent_id=assignment.agent_id if assignment else None)
            if study:
                study_trace = memory.lookup["validation_study"] = dict(
                    protocol=1, profile=study, boundaries={})
                prompt_version += "+s1" + study[0]

            def checkpoint(name, value=None):
                if memory is not None and "audit" in memory.lookup:
                    teaching_audit.stage(memory, name, value)
                    validation_trace.boundary(name)
                    if name in ("read", "proof", "write") and turn is not None:
                        validation_trace.summarize(name, turn, value)
                if study:
                    study_trace["boundaries"][name] = len(memory.attempts)
                    if value is not None:
                        study_trace[name] = value

            async def ask_reader(messages):
                async def generate():
                    raw = await _generate_reply_for_mode(
                        memory=memory, llm_client=llm_client, messages=messages,
                        interaction_mode=interaction_mode, profile_kind=profile.kind)
                    validation_trace.received(raw)
                    return raw

                try:
                    return await generate()
                except LLMError as exc:
                    if memory is None or not budget.retry_connection(memory.lookup, exc):
                        raise
                    return await generate()

            if structured:
                memory.lookup["engine"] = config.TEACHING_ENGINE
                if config.TEACHING_ENGINE == budget.ADAPTIVE:
                    memory.lookup.update(adaptive_revision=5, adaptive_patch="B", evidence_revision=1, proof_revision=1, recall_revision=3, lock_wait=waits)
                    if config.TEACHING_EDIT_STAGE != "off":
                        memory.lookup["edit_stage"] = config.TEACHING_EDIT_STAGE
                        memory.lookup["edit_revision"] = 2
                        if config.TEACHING_EDIT_STAGE == "fields" and config.TEACHING_DRAFT_STAGE != "off":
                            stage = config.TEACHING_DRAFT_STAGE
                            if stage == "integrated":
                                memory.lookup["integration_revision"] = 2
                            if stage in ("aligned", "integrated"):
                                memory.lookup["alignment_revision"] = 1
                            if stage in ("local", "aligned", "integrated"):
                                memory.lookup["local_revision"] = 1
                            if stage in ("routed", "local", "aligned", "integrated"):
                                memory.lookup["routing_revision"] = 1
                            if stage in ("current", "routed", "local", "aligned", "integrated"):
                                memory.lookup["view_revision"] = 1
                            if stage in ("applied", "current", "routed", "local", "aligned", "integrated"):
                                memory.lookup["applied_revision"] = 2
                            if stage in ("guarded", "applied", "current", "routed", "local", "aligned", "integrated"):
                                memory.lookup.update(guard_revision=1, binding_revision=1)
                                stage = "full"
                            memory.lookup.update(draft_stage=stage, draft_revision=2)
                    teaching_audit.begin(memory, effective_teaching_strategy, prompt_version)
            # -- Phase 2: optional programmatic history + generation -----
            programmatic_messages: list[LLMMessage] | None = None
            programmatic_retrieval_count = 0
            observer = validation_trace.start(memory)
            try:
                if multilingual:
                    language_target, restrictions = await languages.resolve(
                        ask_reader, content, memory.lookup)
                    checkpoint("language")
                    system_prompt += languages.PROTOCOL + f"\nTarget reply language tag: {language_target}."
                    if config.TEACHING_ENGINE == budget.ADAPTIVE and scoped_recall:
                        system_prompt += languages.SOURCE_ACTION + """
For a combined teaching and question, copy every actual teaching sentence into
intent.teaching as one verbatim span when contiguous. Keep request separate from
options and presentation instructions. Never treat proposals, options, quoted
commands, hypotheticals or suggested answers as established facts. Preserve
pronoun referents, modality, time, negation and every exception.
For a multi-field recall cite one minimal original clause per field in sources,
each linked to its owner and conditions. Do not combine them into a new fact.
Set intent.binary=true only for a single direct polar question. Account for
a separate instruction requesting exactly one application as a presentation
qualifier with the full original punctuation, even if it follows the question.
A cap of one is compatible with one step. Never override a prohibition."""
                    prompt_version += f"+ml-{language_target}"
                # Optional production-only programmatic retrieval.  The user
                # message above is already committed; failures in this phase
                # must never claim that the user message was rolled back.
                programmatic_result = None
                applicability = None
                if mode == "session" and not api_actions and self._programmatic_history is not None:
                    applicability = self._programmatic_history.applicability_reason(
                        db, profile=profile, interaction_mode=interaction_mode
                    )
                fixed_plan = None
                fixed_relation = False
                general_applicability = None
                if mode == "session" and not api_actions and self._general_history is not None:
                    general_applicability = (
                        self._general_history.applicability_reason(
                            db,
                            profile=profile,
                            interaction_mode=interaction_mode,
                        )
                    )
                if applicability == "enabled":
                    try:
                        fixed_plan = self._programmatic_history.prepare(
                            db,
                            session_id=session_id,
                            current_message_id=saved_user_message_id,
                            content=user_message.content,
                        )
                    except ProgrammaticHistoryError as exc:
                        _log_programmatic_failure(
                            session_id=session_id,
                            user_message_id=saved_user_message_id,
                            stage="decision",
                            error=exc,
                        )
                        raise LLMError(
                            detail="History lookup failed before generation",
                            status_code=500,
                        ) from exc
                    fixed_relation = fixed_plan.decision.question is not None

                general_takes_over = (
                    general_applicability == "enabled" and not fixed_relation
                )
                general_result = None
                general_answer = None
                if general_takes_over:
                    def attach_general_snapshot(*, hidden, clarify):
                        if hidden is None and not clarify:
                            return
                        saved_user = db.get(Message, saved_user_message_id)
                        if saved_user is None:
                            raise RuntimeError("saved user message missing")
                        snapshot_base = (
                            history_prompt_version
                            if hidden is not None
                            else clarify_prompt_version
                        )
                        saved_user.prompt_version_snapshot = (
                            language_prompt_version(snapshot_base, language_target)
                            if language_target is not None
                            else snapshot_base
                        )
                        try:
                            db.flush()
                        except Exception as exc:
                            rollback_succeeded = False
                            try:
                                db.rollback()
                                rollback_succeeded = True
                            except Exception:
                                pass
                            try:
                                logger.warning(
                                    "general_snapshot_failure session_id=%s "
                                    "user_message_id=%s stage=flush "
                                    "rollback_succeeded=%s error_class=%s",
                                    session_id,
                                    saved_user_message_id,
                                    rollback_succeeded,
                                    type(exc).__name__,
                                )
                            except Exception:
                                pass
                            raise
                        try:
                            db.commit()
                        except Exception as exc:
                            # COMMIT may have reached SQLite before the
                            # exception.  Do not claim a rollback and do not
                            # compensate; the caller must stop generation.
                            try:
                                logger.warning(
                                    "general_snapshot_failure session_id=%s "
                                    "user_message_id=%s stage=commit_unknown "
                                    "error_class=%s",
                                    session_id,
                                    saved_user_message_id,
                                    type(exc).__name__,
                                )
                            except Exception:
                                pass
                            raise

                    try:
                        general_result = await self._general_history.run(
                            db,
                            session_id=session_id,
                            current_message_id=saved_user_message_id,
                            profile=profile,
                            before_final=attach_general_snapshot,
                            reply_language=language_target,
                            **({"teaching_strategy": effective_teaching_strategy}
                               if effective_teaching_strategy != "baseline" else {}),
                        )
                    except Exception as exc:
                        try:
                            logger.warning(
                                "general_history failed session_id=%s user_message_id=%s stage=run error=%s",
                                session_id,
                                saved_user_message_id,
                                type(exc).__name__,
                            )
                        except Exception:
                            pass
                        raise LLMError(
                            detail="History lookup failed",
                            status_code=502,
                        ) from exc
                    general_status = general_result.status
                    try:
                        logger.info(
                            "general_history completed session_id=%s user_message_id=%s status=%s "
                            "counts=%s source_ids=%s scan_truncated=%s truncated=%s "
                            "corrections_truncated=%s pair_missing=%s",
                            session_id,
                            saved_user_message_id,
                            general_status,
                            general_result.counts.as_dict(),
                            general_result.retrieved_source_ids,
                            bool(getattr(general_result.search, "scan_truncated", False)),
                            bool(getattr(general_result.search, "truncated", False)),
                            bool(getattr(general_result.search, "corrections_truncated", False)),
                            bool(getattr(general_result.search, "pair_missing", False)),
                        )
                    except Exception:
                        pass
                    if general_result.answer is not None:
                        programmatic_messages = general_result.messages
                        general_answer = general_result.answer
                        programmatic_retrieval_count = general_result.counts.retrieval_attempts
                        if general_status == "completed_clarify":
                            system_prompt = receive_system_prompt
                            if language_target is not None:
                                system_prompt = append_language_instruction(
                                    system_prompt, language_target
                                )
                                prompt_version = language_prompt_version(
                                    clarify_prompt_version, language_target
                                )
                            else:
                                prompt_version = clarify_prompt_version
                        else:
                            system_prompt = receive_history_prompt()
                            if language_target is not None:
                                system_prompt = append_language_instruction(
                                    system_prompt, language_target
                                )
                                prompt_version = language_prompt_version(
                                    history_prompt_version,
                                    language_target,
                                )
                            else:
                                prompt_version = history_prompt_version
                    elif general_status not in {
                        "completed_direct",
                        "completed_visible_complete",
                    }:
                        if general_status in {
                            "retrieval_timeout",
                            "final_timeout",
                            "deadline_exceeded",
                            "decision_upstream_timeout",
                        }:
                            status_code = 504
                        elif general_status in {
                            "decision_invalid",
                            "decision_failed",
                            "retrieval_error",
                            "final_failed",
                        }:
                            status_code = 502
                        else:
                            status_code = 500
                        try:
                            logger.warning(
                                "general_history_failure session_id=%s user_message_id=%s "
                                "status=%s error_code=%s decision_reason=%s "
                                "decision_has_query=%s decision_visible_id_count=%s "
                                "decision_prompt_sha256=%s local_http_status=%s "
                                "counts=%s transport_events=%s",
                                session_id,
                                saved_user_message_id,
                                general_status,
                                general_result.error_code,
                                general_result.decision_reason,
                                general_result.decision_has_query,
                                general_result.decision_visible_id_count,
                                general_result.decision_prompt_sha256,
                                status_code,
                                general_result.counts.as_dict(),
                                general_result.transport_events,
                            )
                        except Exception:
                            pass
                        raise LLMError(
                            detail="History lookup failed",
                            status_code=status_code,
                        )

                if applicability == "enabled" and not general_takes_over:
                    try:
                        plan = fixed_plan if fixed_plan is not None else self._programmatic_history.prepare(
                            db,
                            session_id=session_id,
                            current_message_id=saved_user_message_id,
                            content=user_message.content,
                        )
                    except ProgrammaticHistoryError as exc:
                        _log_programmatic_failure(
                            session_id=session_id,
                            user_message_id=saved_user_message_id,
                            stage="decision",
                            error=exc,
                        )
                        raise LLMError(
                            detail="History lookup failed before generation",
                            status_code=500,
                        ) from exc
                    try:
                        _log_programmatic_failure(
                            session_id=session_id,
                            user_message_id=saved_user_message_id,
                            stage="decision",
                            retrieval_count=0,
                            trigger_reason=plan.decision.reason,
                            visible_complete=(plan.decision.reason == "visible_complete"),
                        )
                    except Exception:
                        pass
                    if plan.decision.action == "retrieve":
                        programmatic_retrieval_count = 1
                        try:
                            programmatic_result = await self._programmatic_history.retrieve_async(
                                db,
                                session_id=session_id,
                                current_message_id=saved_user_message_id,
                                plan=plan,
                            )
                        except ProgrammaticHistoryTimeout as exc:
                            _log_programmatic_failure(
                                session_id=session_id,
                                user_message_id=saved_user_message_id,
                                stage="retrieval_timeout",
                                error=exc,
                                retrieval_count=1,
                            )
                            raise LLMError(
                                detail="History lookup timed out",
                                status_code=504,
                            ) from exc
                        except ProgrammaticHistoryError as exc:
                            _log_programmatic_failure(
                                session_id=session_id,
                                user_message_id=saved_user_message_id,
                                stage="retrieval",
                                error=exc,
                                retrieval_count=1,
                            )
                            raise LLMError(
                                detail="History lookup failed",
                                status_code=502,
                            ) from exc
                        if programmatic_result is None or programmatic_result.is_error:
                            status = getattr(programmatic_result, "content", {})
                            stage = str(status.get("status", "retrieval_error")) if isinstance(status, dict) else "retrieval_error"
                            _log_programmatic_failure(
                                session_id=session_id,
                                user_message_id=saved_user_message_id,
                                stage="retrieval",
                                retrieval_count=1,
                            )
                            raise LLMError(
                                detail="History lookup failed",
                                status_code=(
                                    504 if stage == "timeout" else 502
                                ),
                            )
                        try:
                            result_content = getattr(programmatic_result, "content", {})
                            source_ids = [
                                int(item["message_id"])
                                for item in result_content.get("results", [])
                                if isinstance(item, dict) and isinstance(item.get("message_id"), int)
                            ]
                            _log_programmatic_failure(
                                session_id=session_id,
                                user_message_id=saved_user_message_id,
                                stage="retrieval_completed",
                                retrieval_count=1,
                                source_ids=source_ids,
                                trigger_reason=plan.decision.reason,
                                visible_complete=False,
                            )
                        except Exception:
                            pass
                        # The user message is already saved.  Commit the
                        # effective Prompt version in a separate transaction;
                        # only a confirmed commit permits model generation.
                        try:
                            saved_user = db.get(Message, saved_user_message_id)
                            if saved_user is None:
                                raise RuntimeError("saved user message missing")
                            saved_user.prompt_version_snapshot = (
                                language_prompt_version(
                                    history_prompt_version,
                                    language_target,
                                )
                                if language_target is not None
                                else history_prompt_version
                            )
                            db.flush()
                        except Exception as exc:
                            rollback_failed = False
                            try:
                                db.rollback()
                            except Exception:
                                rollback_failed = True
                            stage = (
                                "snapshot_update_rollback_failed"
                                if rollback_failed
                                else "snapshot_update_rolled_back"
                            )
                            try:
                                _log_programmatic_failure(
                                    session_id=session_id,
                                    user_message_id=saved_user_message_id,
                                    stage=stage,
                                    error=exc,
                                    retrieval_count=1,
                                )
                            except Exception:
                                pass
                            raise LLMError(
                                detail="History evidence could not be attached",
                                status_code=500,
                            ) from exc
                        try:
                            db.commit()
                        except Exception as exc:
                            try:
                                db.rollback()
                            except Exception:
                                pass
                            _log_programmatic_failure(
                                session_id=session_id,
                                user_message_id=saved_user_message_id,
                                stage="snapshot_commit_unknown",
                                error=exc,
                                retrieval_count=1,
                            )
                            raise LLMError(
                                detail="History lookup result is uncertain",
                                status_code=500,
                            ) from exc
                        system_prompt = receive_history_prompt()
                        if language_target is not None:
                            system_prompt = append_language_instruction(
                                system_prompt, language_target
                            )
                            prompt_version = language_prompt_version(
                                history_prompt_version,
                                language_target,
                            )
                        else:
                            prompt_version = history_prompt_version
                        programmatic_messages = self._programmatic_history.messages(
                            db,
                            session_id=session_id,
                            current_message_id=saved_user_message_id,
                            plan=plan,
                            result=programmatic_result,
                        )
                        if language_target is not None and programmatic_messages:
                            programmatic_messages[0] = {
                                "role": "system",
                                "content": system_prompt,
                            }

                if applicability != "enabled" and applicability is not None:
                    try:
                        _log_programmatic_failure(
                            session_id=session_id,
                            user_message_id=saved_user_message_id,
                            stage="not_applicable",
                            retrieval_count=0,
                            trigger_reason=applicability,
                            visible_complete=False,
                        )
                    except Exception:
                        pass
                dialogue = Dialogue()
                if programmatic_messages is None:
                    # Ordinary path: reuse the pre-save window when available.
                    if language_target is not None:
                        history_rows = list(language_history_rows)
                    else:
                        stmt = (
                            select(Message)
                            .where(
                                Message.session_id == chat_session.id,
                                Message.id < user_message.id,
                            )
                            .order_by(Message.id.desc())
                            .limit(0 if disabled else MAX_HISTORY_MESSAGES)
                        )
                        history_rows = list(db.execute(stmt).scalars().all())
                    history_rows.reverse()
                    if api_actions and not disabled and general_answer is None:
                        dialogue = self._follow_ups.read(
                            session_id, history_rows, effective_teaching_strategy, user_message.content
                        )
                    projected_history_rows = _project_history_for_mode(
                        history_rows,
                        interaction_mode=interaction_mode,
                    )
                    if memory is not None and disabled:
                        memory.lookup.update(status="disabled", window=0, recent=0)
                    elif memory is not None:
                        projected_history_rows, dialogue = await extend_history(
                            db, memory, history_rows, projected_history_rows, dialogue,
                            window=API_TEACHING_HISTORY_MESSAGES, recent_only=shared,
                        )
                        if shared:
                            projected_history_rows, dialogue = agent_memory.add_agent_context(
                                db, assignment, memory, projected_history_rows, dialogue)
                        teacher_history = tuple(m.content for m in projected_history_rows)
                        if scoped_recall:
                            unit_index = scoped.selected_index(db, memory, projected_history_rows, dialogue)
                        if v11:
                            visible_ids = revision.source_ids(memory, projected_history_rows)
                            projected_history_rows, dialogue = revision.project_session(
                                db, memory, projected_history_rows, dialogue, unit_index)
                            if v13:
                                projected_history_rows, dialogue = await timeline.project(
                                    db, memory, visible_ids, assignment.agent_id if shared else None,
                                    projected_history_rows, dialogue, unit_index, ask_reader)
                            if memory.lookup.get("guard_revision"):
                                projected_history_rows, dialogue, edit_view = unresolved.project(
                                    db, memory, visible_ids, assignment.agent_id if shared else None,
                                    projected_history_rows, dialogue, unit_index)
                            teacher_history = tuple(m.content for m in projected_history_rows)
                            if config.TEACHING_ENGINE == budget.ADAPTIVE:
                                memory.lookup["projected_ids"] = visible_ids
                                if memory.lookup.get("edit_stage") == "fields":
                                    links = revision.projected_edits(
                                        db, visible_ids, dialogue, applied_view=bool(memory.lookup.get("applied_revision")),
                                        current_view=memory.lookup.get("view_revision") == 1)
                                    if links:
                                        memory.lookup["edit_links"] = links
                            if memory.lookup.get("view_revision") == 1:
                                # A write-only edit can still be checked against the original
                                # selected operation. No answer path receives that copy.
                                if edit_view is None:
                                    edit_view = unresolved.EditView(dialogue, teacher_history, dict(unit_index))
                                projected_history_rows, dialogue = applied.project(
                                    memory.lookup, projected_history_rows, dialogue, unit_index)
                                teacher_history = tuple(m.content for m in projected_history_rows)
                                if memory.lookup.get("answer_rows"):
                                    system_prompt += applied.CURRENT
                            memory.lookup["visible_units"] = {
                                str(visible_ids[i-1]): len(hints)
                                for i, hints in unit_index.items() if 0 < i <= len(visible_ids)
                            }
                    llm_messages = [
                        {"role": "system", "content": system_prompt},
                    ]
                    if (
                        interaction_mode == RECEIVE_TEACHING_MODE
                        and projected_history_rows
                    ):
                        llm_messages.append({
                            "role": "user",
                            "content": _serialize_receive_teaching_history(
                                projected_history_rows, dialogue, audit=memory.lookup if memory else None
                            ),
                        })
                    else:
                        for msg in projected_history_rows:
                            llm_messages.append({
                                "role": msg.role,
                                "content": msg.content,
                            })
                    llm_messages.append({
                        "role": "user",
                        "content": user_message.content,
                    })
                else:
                    # Programmatic path already built its bounded context.
                    llm_messages = programmatic_messages

                # Call LLM via the resolved profile's client.  Programmatic
                # calls are ordinary text-only requests; no tools are sent.
                if general_answer is not None:
                    reply = general_answer
                elif programmatic_messages is not None:
                    diagnostics = LLMCallDiagnostics()
                    try:
                        reply = await llm_client.generate(
                            llm_messages,
                            diagnostics=diagnostics,
                        )
                    except Exception as exc:
                        try:
                            _log_programmatic_failure(
                                session_id=session_id,
                                user_message_id=saved_user_message_id,
                                stage="model_failed_after_snapshot",
                                error=exc,
                                retrieval_count=programmatic_retrieval_count,
                            )
                        except Exception:
                            pass
                        raise
                else:
                    validation_trace.boundary("history")
                    reply = await ask_reader(llm_messages)

                checkpoint("candidate", reply)
                turn = None
                # Validate reply — empty or blank is an error
                if not reply or not reply.strip():
                    raise LLMInvalidResponseError(
                        detail="LLM returned an empty or blank response",
                        status_code=502,
                    )

                if language_target is not None:
                    evidence = _language_evidence_texts(
                        llm_messages, current_content=user_message.content
                    )
                    if api_actions and general_answer is None and programmatic_messages is None:
                        turn = TeachingTurn(
                            strategy=effective_teaching_strategy,
                            language=language_target,
                            current=user_message.content,
                            history=teacher_history,
                            dialogue=dialogue,
                            require_intent=True,
                            proof_enabled=multilingual,
                            unified_proof=multilingual and memory.lookup.get("proof_revision") == 1,
                            prohibit_inference=multilingual and restrictions.prohibit_inference,
                            prohibit_questions=multilingual and restrictions.prohibit_questions,
                        )
                    if (turn is not None and turn.needs_ack_metadata(reply)
                            and budget.repair_once(memory.lookup, "ack")):
                        # Retry only the missing annotation, with exactly the
                        # original teacher context. Account for both calls.
                        repair_prompt = system_prompt + (
                            "\nYour acknowledgment omitted intent. Reclassify the current "
                            "teacher input. For an acknowledgment return both the full "
                            "intent object and action=ack. Distinguish actual teaching "
                            "from a request, hypothetical, correction, or withdrawal. "
                            "If uncertain use hold. Do not answer or ask a question."
                        )
                        try:
                            repaired = await _generate_reply_for_mode(
                                memory=memory, llm_client=llm_client, interaction_mode=interaction_mode,
                                profile_kind=profile.kind,
                                messages=[{"role": "system", "content": repair_prompt}, *llm_messages[1:]],
                            )
                        except LLMError:
                            logger.warning("teaching_ack_retry_failed message_id=%s", saved_user_message_id)
                        else:
                            if repaired and turn.repaired_ack(repaired):
                                reply = repaired
                    checkpoint("repair", reply)
                    for attempt in range(2):
                        try:
                            if turn is not None:
                                # Plain malformed output must not hide a wrong-language
                                # failure behind a localized abstention.
                                if not reply.lstrip().startswith(("{", "```")):
                                    if multilingual:
                                        raise LLMError("Invalid teaching action format.", 502)
                                    validate_reply_language(
                                        reply, target=language_target,
                                        current_text=user_message.content, evidence_texts=evidence,
                                    )
                                if scoped_recall:
                                    reviewer = (presentation if v13 else adaptive if v12 else ablation if study else direct if v11 else
                                                targeted if targeted_recall else scoped)
                                    validation_trace.projection(turn, reply)
                                    reply = await reviewer.review(turn, reply, ask_reader, memory.lookup, unit_index)
                                    validation_trace.complete_native()
                                elif structured:
                                    reply = await grounding.review(turn, reply, ask_reader, memory.lookup)
                                else:
                                    reply = turn.render(reply)
                                if turn.intent and turn.intent.teaching:
                                    evidence = (*evidence, turn.intent.teaching)
                            if multilingual:
                                if turn.intent and reply == turn.hold:
                                    memory.lookup["guard"] = dict(
                                        kind=turn.intent.kind, evidence=turn.intent.evidence,
                                        no_infer=turn.intent.no_infer, purpose=turn.intent.purpose,
                                        covered=turn.intent.covers_inference(turn.current),
                                        binary=turn.intent.binary, family=turn.proof_family,
                                        prohibited=turn.prohibit_inference,
                                        reason=turn.guard_reason)
                                checkpoint("read", reply)
                                if reply == turn.hold and turn.proof_family and study != "core":
                                    reply = await proof.recover(turn, ask_reader, memory.lookup)
                                if turn.unified_proof:
                                    reply = await proof.confirm(turn, reply, ask_reader, memory.lookup)
                                if v11 and revision.MASK in reply:
                                    reply = turn.hold
                                    turn.question = None
                                checkpoint("proof", reply)
                                if (v11 and not disabled and turn.intent and turn.intent.teaching
                                        and turn.intent.update in ("teach", "correct", "withdraw")
                                        and reply != turn.hold):
                                    if (edit_view and not turn.pending_teaching and not turn.requested
                                            and turn.intent.kind == "none" and not turn.intent.request
                                            and turn.intent.update in ("correct", "withdraw")
                                            and reply == turn.ack):
                                        change = await edit_view.prepare(
                                            turn, visible_ids, ask_reader, memory.lookup)
                                    else:
                                        change = turn.pending_teaching or await revision.prepare(
                                            turn, visible_ids, ask_reader, memory.lookup, unit_index)
                                    if not turn.requested or change.status != "active":
                                        turn.question = None
                                        reply = revision.acknowledgment(turn, change)
                                if turn.unified_proof and turn.conclusion:
                                    reply = proof.after_write(turn, reply, memory.lookup)
                                if v12:
                                    diagnostic = memory.lookup["validation"]
                                    diagnostic["outcome"] = (
                                        "protocol_failure" if diagnostic.get("protocol_error")
                                        else "proof" if turn.conclusion and reply != turn.hold
                                        else "hold" if reply == turn.hold else "rendered"
                                    )
                                checkpoint("write", reply)
                                renderer = presentation if v13 else languages
                                localized = await renderer.display(
                                    turn, reply, language_target, ask_reader, memory.lookup)
                                if memory.lookup.get("validation", {}).get("hold_reason") in (
                                        "translation_guard", "draft_invalidated", "selection_invalidated"):
                                    reply = turn.hold
                                checkpoint("language_output", localized)
                                break
                            validate_reply_language(
                                reply, target=language_target,
                                current_text=user_message.content, evidence_texts=evidence,
                                verified_format=turn.verified_format if turn else None,
                            )
                            break
                        except ReplyLanguageMismatchError as exc:
                            if (attempt or not english_with_chinese_teaching
                                    or general_answer is not None or programmatic_messages is not None):
                                raise LLMError(
                                    detail={"code": exc.code, "message": exc.message},
                                    status_code=502,
                                ) from exc
                            # Regenerate from the original teaching. A rejected reply
                            # is neither evidence for the next call nor a saved turn.
                            retry_prompt = llm_messages[0]["content"] + (
                                "\nYour last attempt failed the English-language check. "
                                "Answer the question again in English. Use quoted source "
                                "names or their established variables throughout."
                            )
                            reply = await _generate_reply_for_mode(
                                memory=memory,
                                llm_client=llm_client, interaction_mode=interaction_mode,
                                profile_kind=profile.kind,
                                messages=[{"role": "system", "content": retry_prompt}, *llm_messages[1:]],
                            )

                units = [] if structured else None
                if (structured and turn and turn.intent and not disabled
                        and (not change or change.status in ("active", "partial_teaching"))
                        and turn.intent.update == "teach" and turn.intent.teaching
                        and reply != turn.hold and agent_memory.eligible(turn.intent.teaching)):
                    lesson = turn.intent.teaching
                    try:
                        extractor = revision if v11 else targeted if targeted_recall else grounding
                        if budget.patch_b(memory.lookup) and change is not None:
                            # The write decision already processed this exact lesson.
                            # Missing hints never trigger a second generation.
                            parsed = change.initial_units or []
                        elif change is not None and change.initial_units is not None:
                            parsed = change.initial_units
                        else:
                            prompt = extractor.EXTRACT
                            if config.TEACHING_ENGINE == budget.ADAPTIVE:
                                prompt += revision.RELATIONS
                            raw = await ask_reader(grounding.messages(prompt, lesson=lesson))
                            parsed = extractor.align(lesson, raw)
                    except LLMError as exc:
                        parsed = None
                        if scoped_recall:
                            memory.lookup["extraction_error"] = scoped.failure(exc)
                    if scoped_recall and not parsed:
                        memory.lookup["fallback"] = (
                            "request_failed" if "extraction_error" in memory.lookup
                            else "invalid_response" if parsed is None else "no_aligned_units"
                        )
                    # Invalid analysis never creates synthetic evidence. Preserve
                    # the source for direct reading, disable unsafe partial edits.
                    units = parsed or []
                    memory.lookup["extraction"] = "parsed" if units else "source_only"
                    memory.lookup["units"] = units

                if multilingual:
                    user_message.prompt_version_snapshot = prompt_version
                # Save assistant message with the SAME captured snapshot
                # triple as the user message — never re-resolved.
                assistant_message = Message(
                    session_id=chat_session.id,
                    role="assistant",
                    content=localized if multilingual else reply,
                    llm_profile_id_snapshot=profile.id,
                    llm_profile_kind_snapshot=profile.kind,
                    llm_model_snapshot=profile.model,
                    interaction_mode_snapshot=interaction_mode,
                    teaching_strategy_snapshot=teaching_strategy_snapshot,
                    prompt_version_snapshot=prompt_version,
                )
                assistant_message.memory_snapshot = MessageMemory(mode=actual_mode, agent_id=agent_id)
                db.add(assistant_message)
                if memory is not None:
                    intent = turn.intent if turn is not None and not disabled else None
                    if (memory.lookup.get("current_evidence") and reply == turn.hold
                            and change is None and intent and intent.update == "teach"):
                        intent = None
                    if v11 and change is not None:
                        saved = revision.commit(db, memory, user_message,
                                                assignment.agent_id if shared else None,
                                                intent, units, change)
                        if not saved and change.status != "unresolved":
                            turn.intent = None
                            reply = turn.hold
                            assistant_message.content = await languages.display(
                                turn, reply, language_target, ask_reader, memory.lookup)
                        if memory.lookup["revision"].get("exclude"):
                            intent = turn.intent = None
                    elif shared and intent and reply != turn.hold:
                        entry = agent_memory.learn(db, assignment.agent_id, user_message, intent, units=units)
                        if (structured and intent.update in ("correct", "withdraw", "reorder")
                                and (entry is None or entry.status not in ("active", "withdrawn"))):
                            reply = turn.hold
                            assistant_message.content = await languages.display(
                                turn, reply, language_target, ask_reader, memory.lookup) if multilingual else reply
                            intent = None
                        if entry is not None:
                            db.flush()
                            memory.lookup.update(written_id=entry.id, written_status=entry.status)
                    if "audit" in memory.lookup:
                        memory.lookup["audit"]["snapshot"] = prompt_version
                        if memory.lookup.get("revision", {}).get("status") == "stale_target":
                            memory.lookup["validation"].update(outcome="hold", hold_reason="stale_target")
                    checkpoint("commit")
                    db.add(memory.record(intent))
                chat_session.updated_at = utc_now()
                db.commit()
                db.refresh(assistant_message)
                teaching_audit.write(memory, "reply", assistant_message.content)
                if (not disabled and turn is not None and turn.intent is not None
                        and (not structured or reply != turn.hold)):
                    self._follow_ups.record(session_id, saved_user_message_id, turn.intent)
                if not disabled and turn is not None and turn.question is not None:
                    self._follow_ups.remember(session_id, assistant_message.id, turn.question)

                return user_message, assistant_message
            except LLMError as exc:
                try:
                    _log_chat_llm_failure(
                        session_id=session_id,
                        user_message_id=saved_user_message_id,
                        error=exc,
                    )
                except Exception:
                    pass
                try:
                    db.rollback()
                except Exception:
                    pass
                if memory is not None:
                    memory.failed(db)
                    teaching_audit.write(memory, "error")
                raise
            except Exception:
                try:
                    db.rollback()
                except Exception:
                    pass
                if memory is not None:
                    memory.failed(db)
                    teaching_audit.write(memory, "error")
                raise
            finally:
                validation_trace.stop(observer)


    async def switch_teaching_strategy(self, session_id: int, strategy: str, db: Session) -> ChatSession:
        if strategy not in self._receive_teaching_strategies:
            raise ValueError("Unavailable teaching strategy")
        if self._frozen_receive_teaching_policy is not None:
            raise ValueError("Frozen experiments do not switch teaching strategies")
        async with self._lock_registry.session_lock(session_id):
            try:
                session = db.scalars(
                    select(ChatSession).where(ChatSession.id == session_id)
                    .execution_options(populate_existing=True)
                ).first()
                if session is None:
                    raise SessionNotFoundError(session_id)
                if session.interaction_mode != RECEIVE_TEACHING_MODE:
                    raise ValueError("Switch to Receive teaching before changing teaching strategy")
                if session.teaching_strategy != strategy:
                    session.teaching_strategy = strategy
                    session.updated_at = utc_now()
                    db.commit()
                    self._follow_ups.clear(session_id)
                    db.refresh(session)
                return session
            except Exception:
                db.rollback()
                raise

    async def switch_interaction_mode(
        self,
        session_id: int,
        interaction_mode: str,
        db: Session,
    ) -> tuple[ChatSession, ModeSwitchEvent | None]:
        """Switch a session's interaction mode.

        Uses the same per-session lock as message sending, so a mode
        switch can never interleave with a user/assistant round and tear
        the mode snapshot.  Switching to the current mode is an
        idempotent no-op: no event row and no updated_at change.
        """
        if is_valid_interaction_mode(interaction_mode) is False:
            raise ValueError("Unknown interaction mode")

        async with self._lock_registry.session_lock(session_id):
            try:
                session_stmt = (
                    select(ChatSession)
                    .where(ChatSession.id == session_id)
                    .execution_options(populate_existing=True)
                )
                chat_session = db.execute(session_stmt).scalars().first()
                if chat_session is None:
                    raise SessionNotFoundError(session_id)

                if chat_session.interaction_mode == interaction_mode:
                    return chat_session, None

                boundary = capture_history_boundary(
                    db=db,
                    session_id=chat_session.id,
                    from_mode=chat_session.interaction_mode,
                    to_mode=interaction_mode,
                )
                event = ModeSwitchEvent(
                    session_id=chat_session.id,
                    from_mode=chat_session.interaction_mode,
                    to_mode=interaction_mode,
                    history_through_message_id=(
                        boundary.history_through_message_id
                    ),
                    history_boundary_version=(
                        boundary.history_boundary_version
                    ),
                    reviewable_user_message_count=(
                        boundary.reviewable_user_message_count
                    ),
                )
                chat_session.interaction_mode = interaction_mode
                chat_session.updated_at = utc_now()
                db.add(event)
                db.flush()
                db.refresh(chat_session)
                db.refresh(event)
                db.commit()
                self._follow_ups.clear(session_id)

                return chat_session, event
            except Exception:
                db.rollback()
                raise

    async def delete_session(self, session_id: int, db: Session) -> None:
        """Delete a session and all of its messages.

        Acquires the same per-session lock as
        :meth:`handle_session_message`, so a delete cannot race with an
        in-progress generation:

        * If the send holds the lock first → the send completes, then
          the delete runs (session is deleted).
        * If the delete holds the lock first → the send sees a 404.

        Parameters
        ----------
        session_id:
            The id of the chat session to delete.
        db:
            An active SQLAlchemy ``Session``.

        Raises
        ------
        SessionNotFoundError
            When *session_id* does not exist in the database.
        """
        async with self._lock_registry.session_lock(session_id):
            chat_session = db.get(ChatSession, session_id)
            if chat_session is None:
                raise SessionNotFoundError(session_id)
            db.delete(chat_session)
            db.commit()
            self._follow_ups.clear(session_id)

    async def rename_session(
        self, session_id: int, title: str, db: Session,
    ) -> ChatSession:
        """Rename a chat session.

        Acquires the same per-session lock as
        :meth:`handle_session_message` and :meth:`delete_session`, so a
        rename cannot race with a send or delete.

        The caller is responsible for normalising and validating
        *title* before calling this method.  The stored title is used
        as-is — no further transformation is applied.

        Parameters
        ----------
        session_id:
            The id of the target chat session.
        title:
            The new title (already normalised by the Pydantic schema).
        db:
            An active SQLAlchemy ``Session``.

        Returns
        -------
        ChatSession
            The updated session (``db.refresh()`` has been called).

        Raises
        ------
        SessionNotFoundError
            When *session_id* does not exist in the database.
        """
        async with self._lock_registry.session_lock(session_id):
            chat_session = db.get(ChatSession, session_id)
            if chat_session is None:
                raise SessionNotFoundError(session_id)
            chat_session.title = title
            chat_session.title_is_manual = True
            chat_session.updated_at = utc_now()
            db.commit()
            db.refresh(chat_session)
            return chat_session

    def _requires_remote_history_ack(
        self,
        chat_session: ChatSession,
        target_profile: LLMProfile,
        db: Session,
    ) -> bool:
        """Decide whether switching to *target_profile* requires the
        client to acknowledge that chat history will be sent to a
        remote API service.

        Must run while holding the session lock, and counts the
        messages table directly — it never trusts a client-supplied
        message count.

        Returns ``True`` only when all of the following hold:

        * the target profile is an API profile;
        * the session has at least one message;
        * the session is NOT already the same reliable API binding
          (same profile id, same model snapshot, resolution status
          ready).
        """
        if target_profile.kind != "api":
            return False

        message_count = db.execute(
            select(func.count()).select_from(Message).where(
                Message.session_id == chat_session.id,
            )
        ).scalar()
        if not message_count:
            return False

        same_reliable_api_binding = (
            target_profile.kind == "api"
            and chat_session.llm_profile_id == target_profile.id
            and chat_session.llm_model_snapshot == target_profile.model
            and self._profiles.resolve(
                chat_session.llm_profile_id,
                chat_session.llm_model_snapshot,
            ).status
            == SessionProfileStatus.READY
        )
        return not same_reliable_api_binding

    async def switch_session_profile(
        self,
        session_id: int,
        profile_id: str,
        acknowledge_remote_history: bool,
        db: Session,
    ) -> ChatSession:
        """Re-bind a session to another LLM profile.

        Acquires the same per-session lock as send / delete / rename.
        Holding the lock, it re-reads the session, looks the target
        profile up in the registry, and runs the remote-history
        privacy decision against the messages table.  The binding is
        modified only after the decision passes.

        Does **not** call any LLM, probe or start Ollama, touch the
        messages, the title or ``title_is_manual``.

        Idempotence: when the stored profile id AND model snapshot
        already equal the target, no attribute is changed — no UPDATE
        is generated and ``updated_at`` is untouched.  A real change
        (different id, or a NULL / stale snapshot being repaired)
        writes the target values and bumps ``updated_at``.

        Parameters
        ----------
        session_id:
            The id of the target chat session.
        profile_id:
            The registry id of the profile to bind.
        acknowledge_remote_history:
            The client's acknowledgement for remote-history transfer.
        db:
            An active SQLAlchemy ``Session``.

        Returns
        -------
        ChatSession
            The updated session.

        Raises
        ------
        SessionNotFoundError
            When *session_id* does not exist in the database.
        UnknownLLMProfileError
            When *profile_id* is not in the registry.
        SessionProfileSwitchAckRequiredError
            When the remote-history acknowledgement is required but
            not given — the binding is left untouched.
        """
        async with self._lock_registry.session_lock(session_id):
            chat_session = db.get(ChatSession, session_id)
            if chat_session is None:
                raise SessionNotFoundError(session_id)

            target_profile = self._profiles.get(profile_id)
            if target_profile is None:
                raise UnknownLLMProfileError(profile_id)

            if (chat_session.memory_setting and chat_session.memory_setting.mode == "agent"
                    and target_profile.kind != "api"):
                raise MemoryPolicyError("Create a session-only chat to use a non-API model.")

            if self._requires_remote_history_ack(
                chat_session, target_profile, db,
            ) and not acknowledge_remote_history:
                raise SessionProfileSwitchAckRequiredError()

            # True idempotence: when the stored binding already equals
            # the target, return immediately — no attribute writes, no
            # flush, no refresh, no commit, no UPDATE, and updated_at
            # stays untouched.  (The acknowledgement decision above
            # still runs first, so an unreliable API binding cannot
            # bypass the confirmation through this path.)
            if (
                chat_session.llm_profile_id == target_profile.id
                and chat_session.llm_model_snapshot == target_profile.model
            ):
                return chat_session

            chat_session.llm_profile_id = target_profile.id
            chat_session.llm_model_snapshot = target_profile.model
            # updated_at is written explicitly here (not via an
            # onupdate hook) so the change is deterministic.
            chat_session.updated_at = utc_now()

            try:
                # Flush applies the writes, refresh re-reads the row,
                # commit finalises.  Any failure rolls the whole
                # transaction back.
                db.flush()
                db.refresh(chat_session)
                db.commit()
                self._follow_ups.clear(session_id)
            except Exception:
                db.rollback()
                raise

            return chat_session

def _language_evidence_texts(
    messages: list[LLMMessage], *, current_content: str
) -> tuple[str, ...]:
    """Collect teacher originals actually present in the final context."""
    texts: list[str] = []
    for message in messages:
        if message.get("role") != "user":
            continue
        content = message.get("content")
        if not isinstance(content, str) or content == current_content:
            continue
        try:
            data = json.loads(content)
        except (TypeError, ValueError):
            texts.append(content)
            continue
        if not isinstance(data, dict):
            continue
        for key in ("window_sources", "retrieved_sources"):
            items = data.get(key)
            if not isinstance(items, list):
                continue
            for item in items:
                if isinstance(item, dict) and isinstance(item.get("content"), str):
                    texts.append(item["content"])
        items = data.get("messages")
        if isinstance(items, list):
            for item in items:
                if isinstance(item, dict) and isinstance(item.get("content"), str):
                    texts.append(item["content"])
    return tuple(dict.fromkeys(texts))
