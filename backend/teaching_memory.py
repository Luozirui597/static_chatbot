"""Source-only long-term memory shared by ordinary API teaching strategies."""
from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import asdict, dataclass, field, replace

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.general_history.anchors import anchor_matches, anchor_weight, extract_anchors
from backend.general_history.search import AnchorSearch, SearchError, SearchLimits, SearchTimeout
from backend.general_history.types import Anchor
from backend.knowledge.units import mask_values
from backend.models import Message, TeachingMemoryRecord
from backend.programmatic_history.service import ProgrammaticHistoryService
from backend.review_diagnostics import LLMCallDiagnostics
from backend.teaching_actions import _CORRECTION, _RETIRED, _WITHDRAW
from backend.teaching_followups import Dialogue
from backend.teaching_intent import Intent

_LOG = logging.getLogger(__name__)
# Database candidate budget and prompt budget are independent.
_SEARCH = SearchLimits(max_scan_messages=2000, max_scan_chars=500_000,
                       max_results=24, max_result_chars=24_000)
_MAX_SOURCES = 6
_MAX_CHARS = 4000
_EDITS = {"correct", "withdraw", "reorder"}


def _digest(session: int, message: int, text: str) -> str:
    return hashlib.sha256(f"{session}:{message}:{text}".encode()).hexdigest()


@dataclass
class MemoryTrace:
    session: int
    message: int
    text: str
    lookup: dict = field(default_factory=lambda: dict(
        version=3, status="within_window", candidates=[], source_ids=[], excluded={},
    ))
    attempts: list[dict] = field(default_factory=list)

    def record_attempt(self, diagnostics: LLMCallDiagnostics) -> None:
        usage = diagnostics.token_usage
        self.attempts.append(dict(
            status=diagnostics.http_status, elapsed_ms=diagnostics.call_elapsed_ms,
            usage=asdict(usage) if usage is not None else None,
        ))
        if self.lookup.get("adaptive_revision") == 5:
            category = diagnostics.error_category
            self.attempts[-1].update(
                error_category=getattr(category, "value", None),
                finish_reason=diagnostics.finish_reason,
                content_chars=diagnostics.response_content_chars)

    def record(self, intent: Intent | None) -> TeachingMemoryRecord:
        annotation = None
        if intent is not None:
            # Only offsets into the original user row can furnish evidence.
            masks = self.lookup.get("revision", {}).get("source_masks")
            if masks is not None:
                start = self.lookup["revision"]["statement_start"]
                original = self.text[start:start + len(intent.teaching)]
                if (intent.update != "teach" or not intent.teaching or start < 0
                        or _masked_excerpt(original, masks) != intent.teaching):
                    raise ValueError("Invalid masked teaching offsets")
            else:
                start = self.text.index(intent.teaching)
            annotation = json.dumps(dict(
                start=start, length=len(intent.teaching), update=intent.update,
                **({"masks": masks} if masks is not None else {}),
                retired=intent.retired, replacement=intent.replacement, scope=intent.scope,
            ), ensure_ascii=False)
        return TeachingMemoryRecord(
            message_id=self.message,
            source_digest=_digest(self.session, self.message, self.text),
            annotation=annotation, retrieval=json.dumps(self.lookup),
            attempts=json.dumps(self.attempts),
        )

    def failed(self, db: Session) -> None:
        # The teacher message was already committed. Preserve usage even for
        # rejected responses, but never publish a failed turn as teaching.
        try:
            if db.get(TeachingMemoryRecord, self.message) is None:
                self.lookup["failed"] = True
                db.add(self.record(None))
                db.commit()
        except Exception:
            db.rollback()
            _LOG.warning("teaching_memory_audit_failed message_id=%s", self.message)


def _masked_excerpt(text, masks):
    # Masks are relative to the original excerpt. Never join across a gap.
    if not isinstance(masks, list) or not 1 <= len(masks) <= 64:
        return ""
    previous = 0
    for pair in masks:
        if (not isinstance(pair, list) or len(pair) != 2 or any(type(n) is not int for n in pair)
                or not previous <= pair[0] < pair[1] <= len(text)):
            return ""
        previous = pair[1]
    return mask_values(text, masks)


def _annotation(row: Message, record: TeachingMemoryRecord | None) -> Intent | None:
    if (not record or not record.annotation or row.role != "user"
            or row.interaction_mode_snapshot != "receive_teaching"
            or record.source_digest != _digest(row.session_id, row.id, row.content)):
        return None
    try:
        meta = json.loads(record.annotation)
        start, length = meta["start"], meta["length"]
        if not (0 <= start <= start + length <= len(row.content)):
            return None
        teaching = row.content[start:start + length]
        if "masks" in meta:
            teaching = _masked_excerpt(teaching, meta["masks"])
            if not teaching or meta["update"] != "teach":
                return None
        if any(meta[k] not in teaching for k in ("scope", "replacement")):
            return None
        # No historical request or permission can authorize an action now.
        return Intent("none", "", meta["update"], teaching, True, True,
                      retired=meta["retired"], replacement=meta["replacement"],
                      scope=meta["scope"])
    except (ValueError, TypeError, KeyError):
        return None


def _anchors(text: str) -> list[Anchor]:
    items = extract_anchors(text)
    # Chinese questions often have no spaces around the subject.
    for span in re.findall(r"[一-鿿]{2,}", text):
        for i in range(len(span) - 1):
            pair = span[i:i+2]
            item = Anchor("cjk", pair, pair)
            if item not in items:
                items.append(item)
            if len(items) >= 24:
                return items
    return items


def _conflict(source: str, newer: Intent | str | None) -> bool:
    if newer is None:
        return True  # missing provenance, digest mismatch or corrupt annotation
    if isinstance(newer, str):
        # A rejected proposal never supplies evidence. Unresolved edits
        # and short references fail closed. A separate, unrelated topic
        # need not invalidate all earlier teaching in this conversation.
        if any(p.search(newer) for p in (_CORRECTION, _RETIRED, _WITHDRAW)):
            return True
        keys = _anchors(newer)
        matches = [a for a in keys if anchor_matches(source, a)]
        # A single interior two-character match can just be grammatical
        # overlap. Retain an exact term, a subject prefix, or two matches.
        if len(keys) < 2 or len(matches) >= 2:
            return True
        return any(a.kind != "cjk" or len(a.text) > 2
                   or source.startswith(a.text) or newer.startswith(a.text)
                   for a in matches)
    if newer.update not in _EDITS:
        return False
    text = source.casefold()
    retired = newer.retired.strip(" .。").casefold()
    if retired and retired in text:
        return True
    # A withdrawal may cite subject and value with a space in place of
    # the original copula. Never use this looser check to grant evidence.
    parts = retired.split()
    if len(parts) > 1 and all(part in text for part in parts):
        return True
    if newer.scope:
        return newer.scope.casefold() in text
    # An edit with no reliable binding must not revive an old fact.
    return not retired or newer.update == "reorder"


@dataclass(frozen=True)
class _Excerpt:
    content: str


async def extend_history(db: Session, trace: MemoryTrace, rows: list[Message],
                         recent: list[Message], dialogue: Dialogue, *,
                         window: int, recent_only: bool = False) -> tuple[list, Dialogue]:
    """Prepend verified teaching spans to the model and renderer in the same order."""
    audit = trace.lookup
    audit.update(window=window, recent=len(recent))
    # Rehydrate the meaning of previously accepted teacher spans after
    # a process restart, without reconstructing any question permission.
    indexed = dict(dialogue.intents)
    missing = {m.id: (i, m) for i, m in enumerate(recent, 1) if i not in indexed}
    if missing:
        records = db.scalars(select(TeachingMemoryRecord).where(
            TeachingMemoryRecord.message_id.in_(missing)
        ))
        for record in records:
            i, row = missing[record.message_id]
            event = _annotation(row, record)
            if event is not None:
                indexed[i] = event
        dialogue = replace(dialogue, intents=tuple(sorted(indexed.items())))
    if recent_only or len(rows) < window:
        return recent, dialogue
    start = rows[0].id
    path = ProgrammaticHistoryService.database_path(db)
    anchors = _anchors(trace.text)
    if path is None or not anchors:
        audit["status"] = "no_index" if path is None else "no_anchor"
        return recent, dialogue
    try:
        hits = await AnchorSearch(path, limits=_SEARCH).search(
            session_id=trace.session, current_message_id=trace.message,
            visible_start_id=start, anchors=anchors, question=trace.text,
        )
    except (SearchError, SearchTimeout) as exc:
        audit["status"] = type(exc).__name__
        return recent, dialogue

    candidates = {h["message_id"]: h for h in hits.results}
    audit.update(status=hits.status, candidates=list(candidates),
                 scan_truncated=hits.scan_truncated, omitted=hits.omitted_count)
    if not candidates:
        return recent, dialogue

    # Validate against every intervening teacher update, including ones
    # that did not match the query and those still in the recent window.
    stream = db.execute(
        select(Message, TeachingMemoryRecord)
        .outerjoin(TeachingMemoryRecord, TeachingMemoryRecord.message_id == Message.id)
        .where(Message.session_id == trace.session, Message.role == "user",
               Message.id >= min(candidates), Message.id < trace.message)
        .order_by(Message.id.desc())
    )
    newer: list[Intent | str | None] = []
    ranked = []
    for row, record in stream:
        event = _annotation(row, record)
        hit = candidates.get(row.id)
        if hit is not None:
            if (row.id >= start or hit["truncated"] or row.content != hit["content"]
                    or event is None or event.update not in {"teach", "correct", "reorder"}
                    or not event.teaching or re.search(r"\[inferred\]|[?？]", event.teaching, re.I)
                    or (event.update == "teach" and _RETIRED.search(event.teaching))
                    or (event.update == "correct" and not event.replacement)):
                audit["excluded"][row.id] = "unverified"
            elif any(_conflict(event.teaching, edit) for edit in newer):
                audit["excluded"][row.id] = "superseded_or_uncertain"
            else:
                weight = sum(anchor_weight(a) for a in anchors if anchor_matches(event.teaching, a))
                if weight:
                    ranked.append((weight, row.id, event))
        if event and event.update == "teach" and (
                _WITHDRAW.search(row.content) or _CORRECTION.search(row.content)):
            newer.append(None)
        elif (event is None and record is not None and record.annotation is None
                and record.source_digest == _digest(trace.session, row.id, row.content)):
            newer.append(row.content)
        elif event is None or event.update in _EDITS:
            newer.append(event)

    selected = []
    budget = _MAX_CHARS
    for _, mid, event in sorted(ranked, reverse=True):
        if len(selected) == _MAX_SOURCES or len(event.teaching) > budget:
            audit["excluded"][mid] = "budget"
            continue
        selected.append((mid, event))
        budget -= len(event.teaching)
    if not selected:
        audit["status"] = "no_verified_source"
        return recent, dialogue

    selected.sort()
    audit.update(status="retrieved", source_ids=[mid for mid, _ in selected])
    count = len(selected)
    # Follow-up indices refer to the original recent user sequence. Do not
    # treat disjoint archive records as adjacent turns or new pending asks.
    shifted = replace(
        dialogue,
        original=dialogue.original + count if dialogue.original else None,
        answers=tuple(replace(a, index=a.index + count) for a in dialogue.answers),
        intents=(tuple((i, v) for i, (_, v) in enumerate(selected, 1))
                 + tuple((i + count, v) for i, v in dialogue.intents)),
    )
    return [_Excerpt(event.teaching) for _, event in selected] + recent, shifted
