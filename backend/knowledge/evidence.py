"""Select verification effort only within the projected teaching window."""
from __future__ import annotations

from dataclasses import dataclass, replace
import json
import re

from backend.knowledge import ablation, adaptive, budget, grounding as g, languages
from backend.knowledge.units import MASK
from backend.teaching_actions import _CONDITIONAL, _INTERNAL, _RETIRED, _SOLICITS, _UNLICENSED, _statements

PROTOCOL = """
Keep source extraction separate from language rendering. For a direct recall
report use a verbatim original-language value and source, even when the user
requests another language. Translation happens after evidence verification.
Keep the whole predicate if polarity or a condition is required. A changed
current observation is teaching, not permission to rewrite the past.
"""


@dataclass(frozen=True)
class Unit:
    row: int
    start: int
    end: int
    value: str
    subject: str
    relation: str
    qualified: bool
    roles: dict

    @classmethod
    def read(cls, row, text, raw):
        a, b = raw["start"], raw["end"]
        if not 0 <= a < b <= len(text) or MASK in text:
            return None
        fields = [raw[k] for k in ("value", "subject", "relation")]
        if not all(g.unique(text[a:b], x) for x in fields):
            return None
        return cls(row, a, b, *fields, raw["qualified"], raw.get("roles", {}))

    def plain(self, text):
        r = self.roles
        span = r.get("value")
        return (not self.qualified and r.get("kind") == "fact"
                and r.get("stance") == "asserted" and r.get("negative") is False
                and r.get("join") == "none" and not any(r.get(key) for key in
                    ("source", "time", "condition", "exception", "cause"))
                and span and self.start <= span[0] < span[1] <= self.end
                and text[slice(*span)] == self.value)


def classify(turn, data, intent, choices, audit, index):
    if data.get("action") in ("infer", "apply"):
        return "proof", "rule_request"
    if intent and intent.update != "none":
        return "high", "write"
    if choices:
        return "high", "choice"
    if (not intent or intent.kind != "recall" or intent.binary or intent.evidence == "rule"
            or intent.purpose == "citation" or data.get("action") != "report"
            or "format" in data or data.get("cite") or turn.dialogue.pending
            or turn.dialogue.original or turn.dialogue.answers or audit.get("time_view")):
        return "high", "specialized"
    events = [(i, e) for i, e in turn.dialogue.intents if e.teaching]
    if len(events) != 1 or events[0][1].update != "teach":
        return "high", "history"
    row, event = events[0]
    text = event.teaching
    if (audit.get("adaptive_revision") == 5 and MASK not in text and len(text) <= 4000
            and audit.get("language", {}).get("shape") == "single"):
        # This only admits the full-context semantic literal verifier, never indexed().
        refs = data.get("sources")
        value = data.get("value")
        if (isinstance(refs, list) and len(refs) == 1 and isinstance(refs[0], str)
                and isinstance(value, str) and g.unique(text, value) and g.unique(text, refs[0])):
            hits = [u for raw in index.get(row, ()) if (u := Unit.read(row, text, raw))
                    and u.value == value and u.plain(text) and text[u.start:u.end] in refs[0]]
            if len(hits) == 1 and len(index[row]) > 1 and all(
                    text.count(term) == 1 and term.casefold() in intent.request.casefold()
                    for term in (hits[0].subject, hits[0].relation)):
                return "medium", "requested_field"
    if (len(text) > 2000 or MASK in text or _CONDITIONAL.search(text)
            or any(rx.search(text) for rx in (_INTERNAL, _RETIRED, _SOLICITS, _UNLICENSED))):
        return "high", "qualified"
    units = [Unit.read(row, text, u) for u in index.get(row, ())]
    if not units or any(not u or not u.plain(text) for u in units):
        return "high", "uncertain_scope"
    if len(units) == 1 and len(_statements(text)) == 1 and len(text) <= 500:
        return "medium", "single_fact"
    return "medium", "multiple_facts"


def indexed(turn, data, raw, audit, index):
    # No generative check is needed for an already verified, unambiguous
    # literal identifier with exact subject and relation in the request.
    if audit["risk"]["reason"] != "single_fact":
        return None
    value = data.get("value")
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9._-]*\d[A-Za-z0-9._-]*", value):
        return None
    probe = replace(turn)
    answer, native = ablation.observe(probe, raw)
    if (not adaptive.fast_path(probe, data, answer, index) or answer != value
            or probe.conclusion or probe.question or probe.intent.qualifier):
        return None
    # Require a literal question for one field, never a longer composite
    # containing the same field. Preserve the numeric presentation guard.
    unit = next(index[i][0] for i, e in turn.dialogue.intents if e.teaching)
    # _statements excludes questions. Remove terminal punctuation only
    # for the single-clause check, retaining the literal request elsewhere.
    clause = probe.intent.request.rstrip().rstrip("?？؟")
    if (len(probe.intent.request) > 160 or len(_statements(clause)) != 1
            or value in turn.current or languages.question_count(turn.current) != 1
            or unit["subject"].casefold() == unit["relation"].casefold()):
        return None
    remaining = turn.current.casefold()
    for field in ("subject", "relation"):
        term = unit[field].casefold()
        if not g.unique(remaining, term):
            return None
        remaining = remaining.replace(term, " ", 1)
    if re.search(r"[^\s?？؟:：]", remaining):
        return None
    audit["risk"] = dict(level="low", reason="indexed_identifier")
    audit["validation"] = dict(route="indexed")
    if "validation_study" in audit:
        audit["validation_study"].update(action_input=raw, native=native, route="indexed")
    reply = turn.render(raw)
    if reply == value:
        budget.bind(audit, reply, turn.language)
    return reply


def replacement_proposal(turn, data, intent, reading, lessons, value):
    """Rebuild only a uniquely cited effective edit in the visible projection."""
    if (intent.kind != "recall" or intent.update != "none" or intent.binary
            or intent.evidence == "rule" or intent.purpose == "citation"
            or not intent.request or reading.qualified or "format" in data
            or data.get("cite") or turn.dialogue.pending or turn.dialogue.original
            or turn.dialogue.answers or len(lessons) != 1):
        return None
    events = [e for _, e in turn.dialogue.intents if e.teaching]
    if len(events) != 1 or events[0].update != "correct":
        return None
    change = events[0]
    source, answer = lessons[0], reading.answer.strip()
    if (change.teaching != source or MASK in source or reading.scope != source
            or data.get("sources") != [source] or not change.scope
            or not change.retired or answer != change.replacement
            or not g.unique(source, answer) or value in source
            or not g.unique(source, change.scope)
            or turn._retired(value, [source]) or turn._retired(answer, [source])
            or not turn._replacement(answer, [source])
            or languages.question_count(answer) or _CONDITIONAL.search(source)
            or any(rx.search(answer) for rx in (_INTERNAL, _RETIRED, _SOLICITS, _UNLICENSED))
            or languages.NUMBER.findall(value) != languages.NUMBER.findall(answer)):
        return None
    return json.dumps(dict(intent=data["intent"], action="report", value=answer,
                           sources=[source]), ensure_ascii=False)


def original_proposal(turn, data, intent, reading, lessons, value):
    """Build a fresh source-only proposal, never authorize translated prose."""
    if (not intent or intent.update != "none" or intent.binary or intent.evidence == "rule"
            or intent.purpose == "citation" or not intent.request or reading.qualified
            or data.get("cite") or "format" in data or len(lessons) != 1
            or not value or value in lessons[0] or turn.dialogue.pending
            or turn.dialogue.original or turn.dialogue.answers):
        return None
    quote, answer = reading.scope, reading.answer.strip()
    sources = data.get("sources")
    if (not isinstance(sources, list) or len(sources) != 1 or not isinstance(sources[0], str)
            or not g.unique(lessons[0], sources[0]) or not g.unique(sources[0], answer)
            or not g.unique(lessons[0], answer) or not g.unique(lessons[0], quote)
            or not (sources[0] in quote or quote in sources[0])
            or _CONDITIONAL.search(quote) or languages.question_count(answer)
            or any(rx.search(answer) for rx in (_INTERNAL, _RETIRED, _SOLICITS, _UNLICENSED))):
        return None
    if languages.NUMBER.findall(answer) != languages.NUMBER.findall(value):
        return None
    # Keep the same citations. Native rendering must still accept the
    # original span, including retirement, quantities and source support.
    proposal = json.dumps(dict(intent=data["intent"], action="report", value=answer,
                               sources=sources), ensure_ascii=False)
    probe = replace(turn)
    candidate, native = ablation.observe(probe, proposal)
    if (not native["held"] and candidate == answer and not probe.question
            and not probe.conclusion and probe.verified_format == "value"):
        return proposal
