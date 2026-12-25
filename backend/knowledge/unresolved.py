"""V14.8D. Restrict a disputed current field without changing stored teaching.

Only use negative evidence from the scoped write audit. An unresolved edit
does not become a lesson, a version transition or a successful withdrawal.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import json

from sqlalchemy import func, select

from backend.knowledge import revision
from backend.knowledge.units import MASK, mask_values
from backend.models import Message, MessageMemory, TeachingMemoryRecord
from backend.teaching_followups import Dialogue
from backend.teaching_memory import _Excerpt


def _disputes(db, trace, ids, agent):
    """Resolve a failed write's local row in ITS original projection.

    Existing V14.8B/C records already contain this mapping. Never import
    proposal text, an excluded turn or a source outside the current projection.
    """
    if not ids or trace.lookup.get("memory_mode") != ("agent" if agent else "session"):
        return
    record = TeachingMemoryRecord
    data = record.retrieval

    def field(path):
        return func.json_extract(data, "$." + path)

    # Both the failed turn's immutable binding and its audit must agree.
    scope = ((MessageMemory.mode == "agent", MessageMemory.agent_id == agent,
              field("agent_id") == agent) if agent else
             (MessageMemory.mode == "session", Message.session_id == trace.session))
    row = field("revision.edit.row")
    target = func.json_extract(data, func.printf("$.projected_ids[%d]", row - 1))
    query = (select(record.message_id, target, field("revision.edit.old"),
                    field("revision.checks.independent"), field("revision.checks.whole"),
                    field("revision.edit.scoped_subject"))
             .join(Message, Message.id == record.message_id)
             .join(MessageMemory, MessageMemory.message_id == record.message_id)
             .where(*scope, Message.role == "user", Message.id < trace.message,
                    Message.id > min(ids), func.json_valid(data) == 1,
                    field("memory_mode") == trace.lookup["memory_mode"],
                    field("failed").is_(None), field("edit_revision") == 2,
                    field("revision.status") == "unresolved", field("revision.exclude") == 1,
                    field("revision.classified") == "correct",
                    field("revision.checks.authorized") == 1, field("revision.checks.unique") == 1,
                    field("revision.edit.same_field") == 1,
                    func.json_type(data, "$.revision.edit.row") == "integer", row > 0,
                    target.in_(ids), target < Message.id).order_by(record.message_id))
    for mid, source, raw, independent, whole, subject in db.execute(query):
        if not isinstance(raw, str):
            continue
        try:
            span = json.loads(raw)
        except ValueError:
            continue
        if (isinstance(span, list) and len(span) == 2 and all(type(p) is int for p in span)
                and 0 <= span[0] < span[1]):
            try:
                named = json.loads(subject) if isinstance(subject, str) else None
            except ValueError:
                named = None
            yield mid, source, span, independent == 1, whole == 1, named


@dataclass(frozen=True)
class EditView:
    """Already scoped, after normal retirement and timeline checks."""
    dialogue: Dialogue
    history: tuple[str, ...]
    index: dict

    async def prepare(self, turn, ids, ask, audit):
        # A later explicit, write-only correction can re-address the old
        # field. Never expose this view to answer or proof generation.
        view = replace(turn, dialogue=self.dialogue, history=self.history)
        view.intent = turn.intent
        result = await revision.prepare(view, ids, ask, audit, self.index)
        turn.intent = view.intent
        return result


def project(db, trace, ids, agent, rows, dialogue, index):
    """Apply an additional temporary mask, never undo an existing one."""
    if (not ids or trace.lookup.get("guard_revision") != 1 or len(ids) != len(rows)
            or len(set(ids)) != len(ids)):
        return rows, dialogue, None
    events = dict(dialogue.intents)
    positions = {mid: i for i, mid in enumerate(ids, 1)}
    hidden = {}
    log = []
    history = trace.lookup.get("time_view") or {}
    for mid, source, span, independent, whole, named in _disputes(db, trace, ids, agent):
        i = positions[source]
        e = events.get(i)
        if not e or not e.teaching or e.update not in ("teach", "correct"):
            continue
        value = e.teaching[slice(*span)]
        if MASK in value:
            continue  # a subsequent authorized edit has already hidden this value
        if revision.value_span(e.teaching, value) != span:
            if (not isinstance(named, list) or len(named) != 2 or not all(type(n) is int for n in named)
                    or not 0 <= named[0] < named[1] <= len(e.teaching)):
                continue
            scope = e.teaching[slice(*named)]
            if MASK in scope or revision.scoped_occurrence(e.teaching, scope, value) != span:
                continue
        if e.update == "correct" and (not whole or value != e.replacement):
            continue
        if e.update == "teach" and not independent:
            continue
        # Only the existing timeline can authorize a specific earlier state.
        prior = (not history.get("ambiguous", True)
                 and dict(row=i, span=span) in history.get("historical_fields", []))
        log.append(dict(row=i, source=source, edit=mid, span=span,
                        status="historical" if prior else "masked"))
        if not prior:
            hidden.setdefault(i, set()).add(tuple(span))
    if log:
        trace.lookup["unresolved_fields"] = log
    if not hidden:
        return rows, dialogue, None
    original = EditView(dialogue, tuple(row.content for row in rows), dict(index))
    projected = list(rows)
    for i, intervals in hidden.items():
        e = events[i]
        # An edit row is an operation, never reusable as a free-standing
        # assertion. A plain teaching row can keep its other attributes.
        text = mask_values(e.teaching, intervals) if e.update == "teach" else ""
        events[i] = replace(e, teaching=text, replacement="", retired="", scope="")
        projected[i-1] = _Excerpt(text)
        index.pop(i, None)
    # Confirmation summaries can otherwise override the same source in
    # TeachingTurn._evidence(confirmations=True).
    answers = tuple(a for a in dialogue.answers if a.index not in hidden)
    return projected, replace(dialogue, intents=tuple(sorted(events.items())), answers=answers), original
