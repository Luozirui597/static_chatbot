"""Session-local question references for ordinary API teaching.

Only a rendered, committed question can be pending. Its next teacher turn is
the only possible answer. No stored message, role or prompt snapshot is edited.
"""
from __future__ import annotations

import re
from collections import OrderedDict
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from backend.models import Message
    from backend.teaching_intent import Intent


def polarity(text: str) -> bool | None:
    word = text.strip().rstrip(".!。！").strip().casefold()
    if word in {"yes", "yes it does", "correct", "true", "是", "是的", "对", "对的", "正确", "没错", "成立"}:
        return True
    if word in {"no", "incorrect", "false", "否", "不", "不是", "不对", "错误", "不成立"}:
        return False
    return None


def _key(value: str) -> str:
    return " ".join(value.casefold().split())


@dataclass(frozen=True)
class Question:
    kind: str
    items: tuple[str, ...]
    goal: tuple[str, ...] = ()
    # Only the exact proposition shown in an explicit binary question.
    proposition: str = ""

    def same_topic(self, other: Question) -> bool:
        if self.kind != other.kind:
            return False
        return sorted(map(_key, self.items)) == sorted(map(_key, other.items))


@dataclass(frozen=True)
class Answer:
    index: int  # 1-based position in the unmodified user history
    claim: str
    positive: bool


@dataclass(frozen=True)
class Dialogue:
    pending: Question | None = None
    asked: tuple[Question, ...] = ()
    answers: tuple[Answer, ...] = ()
    original: int | None = None
    intents: tuple[tuple[int, Intent], ...] = ()

    def repeated(self, question: Question) -> bool:
        return any(q.same_topic(question) or (
            q.goal and tuple(map(_key, q.goal)) == tuple(map(_key, question.goal))
        ) for q in self.asked)

    def context(self) -> dict:
        info = {}
        if self.pending and self.pending.proposition and self.intents:
            # Only the type of the pending question. A proposed statement
            # from the assistant is not teacher evidence.
            info["pending_binary"] = True
        if self.answers:
            info["answers"] = [
                {"index": a.index, "statement": a.claim, "confirmed": a.positive}
                for a in self.answers
            ]
        if self.original:
            info["original_index"] = self.original
        return info


class FollowUps:
    """Bounded per-service cache. A restart or eviction forgets pending context."""

    def __init__(self) -> None:
        self._entries: OrderedDict[int, dict[int, Question]] = OrderedDict()
        self._intents: OrderedDict[int, dict[int, Intent]] = OrderedDict()

    def record(self, session_id: int, user_id: int, intent: Intent) -> None:
        self._intents.setdefault(session_id, {})[user_id] = intent
        self._intents.move_to_end(session_id)
        if len(self._intents) > 256:
            self._intents.popitem(last=False)

    def clear(self, session_id: int) -> None:
        self._entries.pop(session_id, None)
        self._intents.pop(session_id, None)

    def remember(self, session_id: int, message_id: int, question: Question) -> None:
        records = self._entries.setdefault(session_id, {})
        records[message_id] = question
        self._entries.move_to_end(session_id)
        if len(self._entries) > 256:
            self._entries.popitem(last=False)

    def read(self, session_id: int, rows: list[Message], strategy: str, current: str) -> Dialogue:
        """Rows are the ordinary pre-send window, oldest first, including both roles."""
        # Keep annotations only for visible, committed turns, never as independent facts.
        annotations = self._intents.get(session_id, {})
        users = [r for r in rows if r.role == "user" and r.session_id == session_id]
        if annotations:
            annotations = {r.id: annotations[r.id] for r in users if r.id in annotations}
            self._intents[session_id] = annotations
        intents = tuple((i, annotations[r.id]) for i, r in enumerate(users, 1) if r.id in annotations)
        records = self._entries.get(session_id)
        if not records or strategy not in ("b", "ab"):
            return Dialogue(intents=intents)
        pending = original = None
        answers, asked, visible = [], [], {}
        user_index = 0
        for i, row in enumerate(rows):
            if row.role == "user":
                user_index += 1
            if not i or row.id not in records or row.role != "assistant":
                continue
            if (row.session_id != session_id or row.teaching_strategy_snapshot != strategy
                    or rows[i - 1].role != "user"):
                continue
            q = records[row.id]
            visible[row.id] = q
            asked.append(q)
            if i + 1 == len(rows):
                pending = q
                continue
            # An intervening turn or an unsuccessful send cannot bind a later yes/no.
            if i + 2 >= len(rows) or rows[i + 1].role != "user" or rows[i + 2].role != "assistant":
                continue
            reply = rows[i + 1]
            if reply.teaching_strategy_snapshot != strategy or rows[i + 2].teaching_strategy_snapshot != strategy:
                continue
            positive = polarity(reply.content)
            meaning = annotations.get(reply.id)
            if (q.proposition and positive is None and meaning
                    and meaning.update in ("confirm", "deny") and meaning.kind == "none"):
                positive = meaning.update == "confirm"
            if q.proposition and positive is not None:
                answers.append(Answer(user_index + 1, q.proposition, positive))
            if (i + 3 == len(rows) and re.search(
                r"\b(?:original|previous|earlier|first) question\b|(?:刚才|原来|上一个|之前)的?问题",
                current, re.I
            )):
                original = user_index
        self._entries[session_id] = visible
        return Dialogue(pending, tuple(asked), tuple(answers), original, intents)
