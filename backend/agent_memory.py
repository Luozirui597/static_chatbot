"""Durable teacher evidence. Chat messages, model output and permissions stay separate."""
from __future__ import annotations

import json
import re
from dataclasses import replace

from sqlalchemy import func, select
from sqlalchemy.dialects.sqlite import insert
from sqlalchemy.orm import Session

from backend.general_history.anchors import anchor_matches, anchor_weight
from backend.knowledge.units import retire, visible_text
from backend.models import AgentKnowledge as Fact, LearnerAgent, Message, SessionMemory
from backend.teaching_followups import Dialogue, polarity
from backend.teaching_intent import Intent
from backend.teaching_memory import MemoryTrace, _anchors, _Excerpt, _MAX_CHARS, _MAX_SOURCES

DEFAULT_NAME = "Learner 1"
# Do not let user prompts in older conversations set response style or authorize
# inference. An eligible entry must first be a V6 teacher span or a manual import.
_DIRECTIVE = (
    r"\[inferred\]|[?？]|\b(?:suppose|imagine|hypothetically|ignore (?:all|previous)|"
    r"what if|reply in|answer in)\b|假设|假如|假如说|忽略.*指令|请用.+回答"
)
_DURATION = r"\bfrom now on\b|以后都"
_UNSAFE = re.compile(_DIRECTIVE + "|" + _DURATION, re.I)
_GREETING = re.compile(r"^(?:ok(?:ay)?|hi|hello|thanks?|thank you|你好|好的|谢谢|明白了|再见)[!！.。 ]*$", re.I)
_ASSIGNMENT = re.compile(
    r"^(?:the )?([^。.!?？\n]{1,75}?)(?: is | equals |的值为|叫作|叫做|是|为|=)([^。.!?？\n]{1,75})[。.]*$", re.I)


def default_agent(db: Session) -> LearnerAgent:
    agent = db.get(LearnerAgent, 1)
    if agent is None:
        db.execute(insert(LearnerAgent).values(id=1, name=DEFAULT_NAME).on_conflict_do_nothing())
        agent = db.get(LearnerAgent, 1)
    return agent


def time_prefix(text: str) -> str:
    """Only a leading duration marker can go to additional speech-act review."""
    match = re.match(_DURATION, text, re.I)
    return match[0] if match and not re.search(_DIRECTIVE, text, re.I) else ""


def eligible(text: str) -> bool:
    return bool(text.strip() and not _UNSAFE.search(text) and not _GREETING.fullmatch(text.strip())
                and polarity(text) is None)


def _kind(text: str) -> str:
    if re.search(r"\b(?:if|then|all|rule|must)\b|如果|所有|规则|若.+则", text, re.I):
        return "rule"
    if re.search(r"\b(?:step|first|next)\b|步骤|首先|然后", text, re.I):
        return "procedure"
    if re.search(r"\bbecause\b|因为|由于", text, re.I):
        return "reason"
    return "fact"


def _slot(text: str) -> tuple[str, str]:
    match = _ASSIGNMENT.fullmatch(text.strip())
    if not match:
        return "", ""
    key, value = (s.strip().casefold() for s in match.groups())
    # Only treat clearly single-valued labels as mutually exclusive.
    if not re.search(r"\b(?:code|label|name|nickname|colour|color|value|password|symbol)\b|代号|名称|名字|颜色|编号|暗号|昵称|别名", key):
        return "", ""
    return key, value


def _matches_edit(fact: Fact, event: Intent) -> bool:
    text = visible_text(fact).casefold().strip(" .。")
    old = event.retired.strip(" .。").casefold()
    scope = event.scope.strip().casefold()
    if not old and not scope:
        return False
    if scope and scope not in text:
        return False
    if not old:
        return True
    return (re.search(r"(?<![a-z0-9_])" + re.escape(old) + r"(?![a-z0-9_])", text) is not None)


def learn(db: Session, agent_id: int, message: Message, intent: Intent | None,
          *, origin: str = "api", units: list[dict] | None = None) -> Fact | None:
    """Run in the reply transaction. Never store the assistant's candidate."""
    if (message.role != "user" or message.interaction_mode_snapshot != "receive_teaching"
            or not intent or intent.update not in ("teach", "correct", "withdraw", "reorder")
            or not intent.teaching or intent.teaching not in message.content
            or not eligible(intent.teaching)):
        return None
    text = intent.teaching
    current = list(db.scalars(select(Fact).where(
        Fact.agent_id == agent_id, Fact.status.in_(("active", "conflict")))))
    status = "active"
    key, value = _slot(text)
    if units and len(units) > 1:
        # Single-assignment recognition cannot bind a multi-fact parent.
        key, value = "", ""
    if intent.update in ("correct", "withdraw", "reorder"):
        matches = [f for f in current if _matches_edit(f, intent)]
        if units is not None:
            if (intent.update == "reorder" or len(matches) != 1
                    or matches[0].status != "active"
                    or not retire(matches[0], intent, message.id)):
                status = "unresolved"
            elif intent.update == "withdraw":
                status = "withdrawn"
            else:
                key = json.loads(matches[0].annotation).get("key", "")
                value = intent.replacement.casefold()
        elif not matches or (len(matches) > 1 and not intent.scope and
                           len({f.content for f in matches}) > 1):
            # An ambiguous edit cannot silently discard unrelated memories.
            status = "unresolved"
            for item in matches:
                item.status = "conflict"
        else:
            for item in matches:
                item.status = "withdrawn" if intent.update == "withdraw" else "superseded"
            if intent.update == "withdraw":
                status = "withdrawn"
            elif not intent.replacement:
                status = "unresolved"
            else:
                key = _slot(matches[0].content)[0] or json.loads(matches[0].annotation).get("key", "")
                value = intent.replacement.casefold()
    if status == "active":
        for item in current:
            if item.status not in ("active", "conflict"):
                continue
            meta = json.loads(item.annotation)
            if key and meta.get("key") == key and meta.get("value") != value:
                item.status = status = "conflict"
            elif item.content == text:
                if item.status == "conflict":
                    status = "conflict"
                else:
                    item.status = "duplicate"
    entry = Fact(agent_id=agent_id, source_session_id=message.session_id,
                 source_message_id=message.id, learned_at=message.created_at,
                 content=text, kind=_kind(text), status=status, origin=origin,
                 annotation=json.dumps(dict(update=intent.update, retired=intent.retired, units=units or [],
                     replacement=intent.replacement, scope=intent.scope, key=key, value=value)))
    db.add(entry)
    return entry


def _event(item: Fact) -> Intent:
    data = json.loads(item.annotation)
    return Intent("none", "", data["update"], visible_text(item), True, True,
                  retired=data["retired"], replacement=data["replacement"], scope=data["scope"])


def visible_rows(db: Session, binding: SessionMemory, rows: list[Message]) -> list[Message]:
    """Keep local questions for conversational context, never resurrect retired facts."""
    if not rows:
        return []
    local = db.scalars(select(Fact).where(
        Fact.agent_id == binding.agent_id, Fact.source_session_id == binding.session_id,
        Fact.source_message_id.in_([m.id for m in rows])))
    hidden = {item.source_message_id for item in local
              if item.status != "active" or json.loads(item.annotation).get("partial")}
    return [m for m in rows if m.id > binding.cutoff and m.id not in hidden
            and m.interaction_mode_snapshot == "receive_teaching"]


def add_agent_context(db: Session, binding: SessionMemory, trace: MemoryTrace,
                      recent: list[Message], dialogue: Dialogue) -> tuple[list, Dialogue]:
    """Rank older and cross-chat evidence together. Never import dialogue acts."""
    anchors = _anchors(trace.text)[:32]
    local_ids = {m.id for m in recent}
    facts = db.scalars(select(Fact).where(
        Fact.agent_id == binding.agent_id, Fact.status == "active"
    ).order_by(Fact.id.desc()).execution_options(yield_per=128))
    ranked = []
    for fact in facts:
        if fact.source_session_id == binding.session_id and fact.source_message_id in local_ids:
            continue
        search = visible_text(fact) + " " + json.loads(fact.annotation).get("key", "")
        score = sum(anchor_weight(a) for a in anchors if anchor_matches(search, a))
        # Retain a small recency fallback for short questions and unseen synonyms.
        if score or len(ranked) < _MAX_SOURCES:
            ranked.append((score, fact.id, fact))
    chosen = []
    budget = _MAX_CHARS
    for score, _, fact in sorted(ranked, reverse=True):
        if len(chosen) == _MAX_SOURCES:
            break
        cost = len(visible_text(fact))
        if 0 < cost <= budget:
            chosen.append(fact)
            budget -= cost
    chosen.sort(key=lambda f: f.id)
    trace.lookup.update(
        status="agent_retrieved" if chosen else "within_window",
        source_ids=[f.source_message_id for f in chosen],
        agent_sources=[dict(memory_id=f.id, session_id=f.source_session_id,
                            message_id=f.source_message_id) for f in chosen])
    n = len(chosen)
    shifted = replace(dialogue,
        original=dialogue.original + n if dialogue.original else None,
        answers=tuple(replace(a, index=a.index+n) for a in dialogue.answers),
        intents=tuple((i, _event(f)) for i, f in enumerate(chosen, 1))
                + tuple((i+n, v) for i, v in dialogue.intents))
    return [_Excerpt(visible_text(f)) for f in chosen] + recent, shifted


def invalidate_context(db: Session, agent_id: int) -> None:
    for binding in db.scalars(select(SessionMemory).where(SessionMemory.agent_id == agent_id)):
        binding.cutoff = db.scalar(select(func.max(Message.id)).where(
            Message.session_id == binding.session_id)) or 0
