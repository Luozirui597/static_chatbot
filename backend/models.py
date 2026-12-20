"""SQLAlchemy ORM models — ChatSession and Message."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import List

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    ForeignKeyConstraint,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    mapped_column,
    relationship,
)


def utc_now() -> datetime:
    """Return a naive UTC datetime for SQLite storage.

    ``datetime.utcnow`` is deprecated as of Python 3.12.  Use
    ``datetime.now(UTC).replace(tzinfo=None)`` instead so SQLite (which
    stores datetimes as strings) works reliably.
    """
    return datetime.now(UTC).replace(tzinfo=None)


# ---------------------------------------------------------------------------
# Declarative base
# ---------------------------------------------------------------------------


class Base(DeclarativeBase):
    pass


# ---------------------------------------------------------------------------
# ChatSession
# ---------------------------------------------------------------------------


class ChatSession(Base):
    __tablename__ = "chat_sessions"
    __table_args__ = (
        CheckConstraint(
            "interaction_mode IN ('receive_teaching', 'corrective')",
            name="ck_chat_sessions_interaction_mode",
        ),
        # SQLite otherwise reuses the highest deleted rowid.  Session ids
        # are externally visible in URLs, so they must never be recycled.
        {"sqlite_autoincrement": True},
    )

    id: Mapped[int] = mapped_column(
        Integer, primary_key=True, autoincrement=True
    )
    title: Mapped[str] = mapped_column(
        String(255), default="New Chat", nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        default=utc_now, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        default=utc_now, onupdate=utc_now, nullable=False
    )

    title_is_manual: Mapped[bool] = mapped_column(
        Boolean,
        default=False,
        server_default="0",
        nullable=False,
    )

    llm_profile_id: Mapped[str] = mapped_column(
        String(50),
        default="default",
        server_default="default",
        nullable=False,
    )

    llm_model_snapshot: Mapped[str | None] = mapped_column(
        String(255),
        nullable=True,
        default=None,
    )

    interaction_mode: Mapped[str] = mapped_column(
        String(30),
        default="receive_teaching",
        server_default="receive_teaching",
        nullable=False,
    )

    messages: Mapped[List["Message"]] = relationship(
        "Message",
        back_populates="session",
        cascade="all, delete-orphan",
        order_by="Message.id",
    )
    memory_setting: Mapped["SessionMemory | None"] = relationship(
        cascade="all, delete-orphan", passive_deletes=True, uselist=False, lazy="select",
    )
    strategy_setting: Mapped["SessionTeachingStrategy | None"] = relationship(
        cascade="all, delete-orphan", uselist=False, lazy="select",
    )

    @property
    def teaching_strategy(self) -> str:
        return self.strategy_setting.strategy if self.strategy_setting else "baseline"

    @teaching_strategy.setter
    def teaching_strategy(self, value: str) -> None:
        if self.strategy_setting is None:
            self.strategy_setting = SessionTeachingStrategy(strategy=value)
        else:
            self.strategy_setting.strategy = value
    mode_switch_events: Mapped[List["ModeSwitchEvent"]] = relationship(
        "ModeSwitchEvent",
        back_populates="session",
        cascade="all, delete-orphan",
        order_by="ModeSwitchEvent.id",
    )

    def __repr__(self) -> str:
        return f"<ChatSession id={self.id} title={self.title!r}>"


# ---------------------------------------------------------------------------
# Message
# ---------------------------------------------------------------------------


class Message(Base):
    __tablename__ = "messages"
    __table_args__ = (
        # Only "user" and "assistant" roles are valid.
        CheckConstraint(
            "role IN ('user', 'assistant')",
            name="ck_messages_role",
        ),
        # Reject purely-whitespace content: empty string, spaces, tabs,
        # newlines, carriage returns, and any mix of them.
        # trim(X, Y) removes characters in Y from both ends of X.
        # char(9)=TAB, char(10)=LF, char(13)=CR, char(32)=SPACE
        CheckConstraint(
            (
                "length(trim(content, "
                "char(9) || char(10) || char(13) || char(32)"
                ")) > 0"
            ),
            name="ck_messages_content_not_blank",
        ),
        CheckConstraint(
            "interaction_mode_snapshot IS NULL OR "
            "interaction_mode_snapshot IN "
            "('receive_teaching', 'corrective')",
            name="ck_messages_interaction_mode_snapshot",
        ),
        UniqueConstraint(
            "id", "session_id", name="uq_messages_id_session",
        ),
    )

    id: Mapped[int] = mapped_column(
        Integer, primary_key=True, autoincrement=True
    )
    session_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("chat_sessions.id", ondelete="CASCADE"),
        nullable=False,
    )
    role: Mapped[str] = mapped_column(String(20), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        default=utc_now, nullable=False
    )

    # Message-level provenance snapshots.  All three are nullable and
    # default to None — messages created before snapshot tracking (and
    # messages created while snapshots are not yet written) keep NULL
    # values; their model source is never fabricated.  The all-null /
    # all-non-null invariant is enforced by the response schema, not
    # by a SQLite CHECK constraint (adding one would require a table
    # rebuild).
    llm_profile_id_snapshot: Mapped[str | None] = mapped_column(
        String(50), nullable=True, default=None
    )
    llm_profile_kind_snapshot: Mapped[str | None] = mapped_column(
        String(20), nullable=True, default=None
    )
    llm_model_snapshot: Mapped[str | None] = mapped_column(
        String(255), nullable=True, default=None
    )
    interaction_mode_snapshot: Mapped[str | None] = mapped_column(
        String(30), nullable=True, default=None
    )
    prompt_version_snapshot: Mapped[str | None] = mapped_column(
        String(50), nullable=True, default=None
    )

    session: Mapped["ChatSession"] = relationship(
        "ChatSession", back_populates="messages"
    )
    strategy_snapshot: Mapped["MessageTeachingStrategy | None"] = relationship(
        cascade="all, delete-orphan", uselist=False, lazy="select",
    )

    memory_snapshot: Mapped["MessageMemory | None"] = relationship(
        cascade="all, delete-orphan", passive_deletes=True, uselist=False, lazy="select",
    )

    @property
    def memory_mode_snapshot(self) -> str | None:
        return self.memory_snapshot.mode if self.memory_snapshot else None

    @property
    def agent_id_snapshot(self) -> int | None:
        return self.memory_snapshot.agent_id if self.memory_snapshot else None

    @property
    def teaching_strategy_snapshot(self) -> str | None:
        return self.strategy_snapshot.strategy if self.strategy_snapshot else None

    @teaching_strategy_snapshot.setter
    def teaching_strategy_snapshot(self, value: str | None) -> None:
        self.strategy_snapshot = (
            MessageTeachingStrategy(strategy=value) if value is not None else None
        )

    def __repr__(self) -> str:
        return (
            f"<Message id={self.id} session_id={self.session_id}"
            f" role={self.role!r}>"
        )


# ---------------------------------------------------------------------------
# SchemaMigration — migration bookkeeping
# ---------------------------------------------------------------------------


class SessionTeachingStrategy(Base):
    __tablename__ = "session_teaching_strategies"
    __table_args__ = (
        CheckConstraint("strategy IN ('baseline', 'a', 'b', 'ab')", name="ck_session_teaching_strategy"),
    )
    session_id: Mapped[int] = mapped_column(
        ForeignKey("chat_sessions.id", ondelete="CASCADE"), primary_key=True,
    )
    strategy: Mapped[str] = mapped_column(String(16), nullable=False)


class MessageTeachingStrategy(Base):
    __tablename__ = "message_teaching_strategies"
    __table_args__ = (
        CheckConstraint("strategy IN ('baseline', 'a', 'b', 'ab')", name="ck_message_teaching_strategy"),
    )
    message_id: Mapped[int] = mapped_column(
        ForeignKey("messages.id", ondelete="CASCADE"), primary_key=True,
    )
    strategy: Mapped[str] = mapped_column(String(16), nullable=False)


class TeachingMemoryRecord(Base):
    """One auditable retrieval and its model attempts per API teacher input."""

    __tablename__ = "teaching_memory_records"
    message_id: Mapped[int] = mapped_column(
        ForeignKey("messages.id", ondelete="CASCADE"), primary_key=True,
    )
    source_digest: Mapped[str] = mapped_column(String(64), nullable=False)
    annotation: Mapped[str | None] = mapped_column(Text)
    retrieval: Mapped[str] = mapped_column(Text, nullable=False)
    attempts: Mapped[str] = mapped_column(Text, nullable=False)


class SchemaMigration(Base):
    __tablename__ = "schema_migrations"

    version: Mapped[str] = mapped_column(
        String(255), primary_key=True
    )
    applied_at: Mapped[datetime] = mapped_column(
        DateTime,
        server_default=func.now(),
        nullable=False,
    )


# ---------------------------------------------------------------------------
# ModeSwitchEvent — interaction-mode transition log
# ---------------------------------------------------------------------------


class ModeSwitchEvent(Base):
    __tablename__ = "mode_switch_events"
    __table_args__ = (
        CheckConstraint(
            "from_mode IN ('receive_teaching', 'corrective')",
            name="ck_mode_switch_events_from_mode",
        ),
        CheckConstraint(
            "to_mode IN ('receive_teaching', 'corrective')",
            name="ck_mode_switch_events_to_mode",
        ),
        CheckConstraint(
            "reviewable_user_message_count IS NULL OR "
            "reviewable_user_message_count >= 0",
            name="ck_mode_switch_events_reviewable_count",
        ),
        UniqueConstraint(
            "id", "session_id", name="uq_mode_switch_events_id_session",
        ),
    )

    id: Mapped[int] = mapped_column(
        Integer, primary_key=True, autoincrement=True
    )
    session_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("chat_sessions.id", ondelete="CASCADE"),
        nullable=False,
    )
    from_mode: Mapped[str] = mapped_column(String(30), nullable=False)
    to_mode: Mapped[str] = mapped_column(String(30), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        default=utc_now, nullable=False
    )
    history_through_message_id: Mapped[int | None] = mapped_column(
        Integer, nullable=True, default=None
    )
    history_boundary_version: Mapped[str | None] = mapped_column(
        String(50), nullable=True, default=None
    )
    reviewable_user_message_count: Mapped[int | None] = mapped_column(
        Integer, nullable=True, default=None
    )

    session: Mapped["ChatSession"] = relationship(
        "ChatSession", back_populates="mode_switch_events"
    )

    def __repr__(self) -> str:
        return "<ModeSwitchEvent session_id=" + str(self.session_id) + ">"


# ---------------------------------------------------------------------------
# HistoryReview — persisted history-review scope and reviewer snapshot
# ---------------------------------------------------------------------------


class HistoryReview(Base):
    __tablename__ = "history_reviews"
    __table_args__ = (
        UniqueConstraint(
            "session_id", "mode_switch_event_id",
            name="uq_history_reviews_session_event",
        ),
        UniqueConstraint(
            "id", "session_id", name="uq_history_reviews_id_session",
        ),
        ForeignKeyConstraint(
            ["mode_switch_event_id", "session_id"],
            ["mode_switch_events.id", "mode_switch_events.session_id"],
            ondelete="CASCADE",
            name="fk_history_reviews_event_session",
        ),
        CheckConstraint(
            "status IN ('pending', 'running', 'completed', 'failed')",
            name="ck_history_reviews_status",
        ),
        CheckConstraint(
            "lower_bound_kind IN ('session_start', 'corrective_switch')",
            name="ck_history_reviews_lower_bound_kind",
        ),
        CheckConstraint(
            "reviewer_llm_profile_kind_snapshot IN "
            "('fake', 'api', 'local')",
            name="ck_history_reviews_reviewer_kind",
        ),
        CheckConstraint(
            "eligible_message_count >= 1",
            name="ck_history_reviews_eligible_count",
        ),
        CheckConstraint(
            "source_message_count >= 1",
            name="ck_history_reviews_source_count",
        ),
        CheckConstraint(
            "eligible_message_count >= source_message_count",
            name="ck_history_reviews_count_order",
        ),
        CheckConstraint(
            "eligible_char_count >= 0",
            name="ck_history_reviews_eligible_chars",
        ),
        CheckConstraint(
            "source_char_count >= 0",
            name="ck_history_reviews_source_chars",
        ),
        CheckConstraint(
            "eligible_char_count >= source_char_count",
            name="ck_history_reviews_char_order",
        ),
        CheckConstraint(
            "attempt_count >= 1",
            name="ck_history_reviews_attempt_count",
        ),
        CheckConstraint(
            "remote_history_ack_message_count IS NULL "
            "OR remote_history_ack_message_count >= 0",
            name="ck_history_reviews_ack_count",
        ),
    )

    id: Mapped[int] = mapped_column(
        Integer, primary_key=True, autoincrement=True
    )
    session_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("chat_sessions.id", ondelete="CASCADE"),
        nullable=False,
    )
    mode_switch_event_id: Mapped[int] = mapped_column(
        Integer, nullable=False
    )
    status: Mapped[str] = mapped_column(String(20), nullable=False)
    lower_bound_kind: Mapped[str] = mapped_column(String(30), nullable=False)
    lower_bound_message_id: Mapped[int | None] = mapped_column(
        Integer, nullable=True, default=None
    )
    upper_bound_message_id: Mapped[int | None] = mapped_column(
        Integer, nullable=True, default=None
    )
    eligible_from_message_id: Mapped[int | None] = mapped_column(
        Integer, nullable=True, default=None
    )
    eligible_through_message_id: Mapped[int | None] = mapped_column(
        Integer, nullable=True, default=None
    )
    eligible_message_count: Mapped[int] = mapped_column(
        Integer, nullable=False
    )
    eligible_char_count: Mapped[int] = mapped_column(
        Integer, nullable=False
    )
    source_from_message_id: Mapped[int | None] = mapped_column(
        Integer, nullable=True, default=None
    )
    source_through_message_id: Mapped[int | None] = mapped_column(
        Integer, nullable=True, default=None
    )
    source_message_count: Mapped[int] = mapped_column(
        Integer, nullable=False
    )
    source_char_count: Mapped[int] = mapped_column(
        Integer, nullable=False
    )
    truncated: Mapped[bool] = mapped_column(
        Boolean(create_constraint=True), nullable=False,
        default=False, server_default="0",
    )
    reviewer_llm_profile_id_snapshot: Mapped[str] = mapped_column(
        String(50), nullable=False
    )
    reviewer_llm_profile_kind_snapshot: Mapped[str] = mapped_column(
        String(20), nullable=False
    )
    reviewer_llm_model_snapshot: Mapped[str] = mapped_column(
        String(255), nullable=False
    )
    prompt_version_snapshot: Mapped[str] = mapped_column(
        String(50), nullable=False
    )
    budget_version_snapshot: Mapped[str] = mapped_column(
        String(50), nullable=False
    )
    selection_policy_version: Mapped[str] = mapped_column(
        String(50), nullable=False
    )
    summary: Mapped[str | None] = mapped_column(
        Text, nullable=True, default=None
    )
    coverage_note: Mapped[str | None] = mapped_column(
        Text, nullable=True, default=None
    )
    raw_output: Mapped[str | None] = mapped_column(
        Text, nullable=True, default=None
    )
    raw_output_truncated: Mapped[bool] = mapped_column(
        Boolean(create_constraint=True), nullable=False,
        default=False, server_default="0",
    )
    error_code: Mapped[str | None] = mapped_column(
        String(50), nullable=True, default=None
    )
    error_message: Mapped[str | None] = mapped_column(
        Text, nullable=True, default=None
    )
    error_details: Mapped[str | None] = mapped_column(
        Text, nullable=True, default=None
    )
    attempt_count: Mapped[int] = mapped_column(
        Integer, nullable=False, default=1, server_default="1",
    )
    remote_history_acknowledged: Mapped[bool] = mapped_column(
        Boolean(create_constraint=True), nullable=False,
        default=False, server_default="0",
    )
    remote_history_acknowledged_at: Mapped[datetime | None] = (
        mapped_column(DateTime, nullable=True, default=None)
    )
    remote_history_ack_message_count: Mapped[int | None] = mapped_column(
        Integer, nullable=True, default=None
    )
    created_at: Mapped[datetime] = mapped_column(
        default=utc_now, nullable=False
    )
    started_at: Mapped[datetime | None] = mapped_column(
        DateTime, nullable=True, default=None
    )
    completed_at: Mapped[datetime | None] = mapped_column(
        DateTime, nullable=True, default=None
    )
    updated_at: Mapped[datetime] = mapped_column(
        default=utc_now, onupdate=utc_now, nullable=False
    )

    def __repr__(self) -> str:
        return (
            "<HistoryReview id=" + str(self.id)
            + " session_id=" + str(self.session_id) + ">"
        )


# ---------------------------------------------------------------------------
# HistoryReviewSource — frozen source messages selected for a review
# ---------------------------------------------------------------------------


class HistoryReviewSource(Base):
    __tablename__ = "history_review_sources"
    __table_args__ = (
        UniqueConstraint(
            "review_id", "message_id",
            name="uq_history_review_sources_review_message",
        ),
        UniqueConstraint(
            "review_id", "seq",
            name="uq_history_review_sources_review_seq",
        ),
        ForeignKeyConstraint(
            ["review_id", "session_id"],
            ["history_reviews.id", "history_reviews.session_id"],
            ondelete="CASCADE",
            name="fk_history_review_sources_review_session",
        ),
        ForeignKeyConstraint(
            ["message_id", "session_id"],
            ["messages.id", "messages.session_id"],
            ondelete="CASCADE",
            name="fk_history_review_sources_message_session",
        ),
        CheckConstraint("seq >= 1", name="ck_history_review_sources_seq"),
        CheckConstraint(
            "content_char_count >= 0",
            name="ck_history_review_sources_char_count",
        ),
    )

    id: Mapped[int] = mapped_column(
        Integer, primary_key=True, autoincrement=True
    )
    review_id: Mapped[int] = mapped_column(Integer, nullable=False)
    session_id: Mapped[int] = mapped_column(Integer, nullable=False)
    message_id: Mapped[int] = mapped_column(Integer, nullable=False)
    seq: Mapped[int] = mapped_column(Integer, nullable=False)
    content_char_count: Mapped[int] = mapped_column(
        Integer, nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        default=utc_now, nullable=False
    )

    def __repr__(self) -> str:
        return (
            "<HistoryReviewSource review_id=" + str(self.review_id)
            + " message_id=" + str(self.message_id) + ">"
        )


# ---------------------------------------------------------------------------
# HistoryReviewFinding — one model finding tied to a persisted source
# ---------------------------------------------------------------------------


class HistoryReviewFinding(Base):
    __tablename__ = "history_review_findings"
    __table_args__ = (
        UniqueConstraint(
            "review_id", "seq",
            name="uq_history_review_findings_review_seq",
        ),
        ForeignKeyConstraint(
            ["review_id", "source_message_id"],
            ["history_review_sources.review_id",
             "history_review_sources.message_id"],
            ondelete="CASCADE",
            name="fk_history_review_findings_review_source",
        ),
        CheckConstraint(
            "seq >= 1", name="ck_history_review_findings_seq",
        ),
        CheckConstraint(
            "verdict IN ('correct', 'incorrect', 'uncertain', "
            "'not_a_claim')",
            name="ck_history_review_findings_verdict",
        ),
        CheckConstraint(
            "length(trim(claim_text, "
            "char(9) || char(10) || char(13) || char(32))) > 0",
            name="ck_history_review_findings_claim_not_blank",
        ),
    )

    id: Mapped[int] = mapped_column(
        Integer, primary_key=True, autoincrement=True
    )
    review_id: Mapped[int] = mapped_column(Integer, nullable=False)
    seq: Mapped[int] = mapped_column(Integer, nullable=False)
    verdict: Mapped[str] = mapped_column(String(20), nullable=False)
    claim_text: Mapped[str] = mapped_column(Text, nullable=False)
    correction_text: Mapped[str | None] = mapped_column(
        Text, nullable=True, default=None
    )
    explanation_text: Mapped[str | None] = mapped_column(
        Text, nullable=True, default=None
    )
    source_message_id: Mapped[int] = mapped_column(
        Integer, nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        default=utc_now, nullable=False
    )

    def __repr__(self) -> str:
        return (
            "<HistoryReviewFinding review_id=" + str(self.review_id)
            + " seq=" + str(self.seq) + ">"
        )


class LearnerAgent(Base):
    __tablename__ = "learner_agents"
    __table_args__ = {"sqlite_autoincrement": True}
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(60), unique=True)


class SessionMemory(Base):
    """Immutable experiment assignment. Pre-upgrade sessions have no row."""
    __tablename__ = "session_memory"
    __table_args__ = (
        CheckConstraint("(mode = 'agent' AND agent_id IS NOT NULL) OR "
                        "(mode IN ('session','disabled') AND agent_id IS NULL)"),
    )
    session_id: Mapped[int] = mapped_column(
        ForeignKey("chat_sessions.id", ondelete="CASCADE"), primary_key=True)
    mode: Mapped[str] = mapped_column(String(12))
    agent_id: Mapped[int | None] = mapped_column(ForeignKey("learner_agents.id"))
    agent: Mapped[LearnerAgent | None] = relationship(lazy="joined")
    # Forget/reset also invalidate short-term context without erasing chat UI.
    cutoff: Mapped[int] = mapped_column(Integer, default=0)


class AgentKnowledge(Base):
    """A verbatim teaching span, independent of chat deletion."""
    __tablename__ = "agent_knowledge"
    __table_args__ = (
        UniqueConstraint("agent_id", "source_session_id", "source_message_id"),
        {"sqlite_autoincrement": True},
    )
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    agent_id: Mapped[int] = mapped_column(ForeignKey("learner_agents.id"), index=True)
    source_session_id: Mapped[int] = mapped_column(Integer)
    source_message_id: Mapped[int] = mapped_column(Integer)
    learned_at: Mapped[datetime] = mapped_column(DateTime)
    content: Mapped[str] = mapped_column(Text)
    kind: Mapped[str] = mapped_column(String(20))
    status: Mapped[str] = mapped_column(String(20), default="active")
    annotation: Mapped[str] = mapped_column(Text)
    origin: Mapped[str] = mapped_column(String(12))


class MessageMemory(Base):
    __tablename__ = "message_memory"
    message_id: Mapped[int] = mapped_column(
        ForeignKey("messages.id", ondelete="CASCADE"), primary_key=True)
    mode: Mapped[str] = mapped_column(String(12))
    agent_id: Mapped[int | None] = mapped_column(Integer)
