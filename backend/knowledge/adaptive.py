"""Risk-based direct recall inside the existing projected teaching context."""
from dataclasses import replace
import json
import re

from backend.exceptions import LLMError
from backend.knowledge import budget, ablation, direct, grounding as g, languages, revision, scoped, targeted
from backend.teaching_actions import (
    _INTERNAL, _SOLICITS, _UNLICENSED, _proposal, _statements, _superseded,
)
from backend.teaching_intent import Intent, ListFormat

PROTOCOL = """
For direct recall, sources contain ONLY exact verbatim teaching passages. Never
cite the request or a formatting instruction. Copy punctuation rather than adding
it. A request for a complete rule requires all of its governing sentences including
limitations and exceptions, verbatim in text. For a requested sequence of taught
values place items in question order, with original units and signs. Identify each
by its owner, attribute and context. Never supply a computed or inferred answer
as a report. Never repeat a JSON key, even inside intent.
"""

# Repetition in the request can be an instruction or a distractor. A literal
# value in the lesson alone is insufficient to authorize this shortcut.
def fast_path(turn, data, answer, index):
    if not ablation.simple(turn, data, answer, index):
        return False
    events = [(i, e) for i, e in turn.dialogue.intents if e.teaching]
    if len(events) != 1:
        return False
    row, event = events[0]
    source = data["sources"][0]
    hits = [u for u in index.get(row, ())
            if answer in event.teaching[u["start"]:u["end"]]]
    if len(hits) != 1:
        return False
    unit, = hits
    roles = unit.get("roles", {})
    if (roles.get("stance") != "asserted" or roles.get("kind") != "fact"
            or roles.get("negative") is not False or roles.get("join") != "none"
            or roles.get("source") or roles.get("time") or unit["qualified"]
            or unit["value"] != answer or not roles.get("value")
            or event.teaching[unit["start"]:unit["end"]] not in source):
        return False
    # Require explicit mention of both fields with boundaries. Leave paraphrases,
    # ambiguous roles and multi-part requests to the independent reader.
    query = turn.intent.request.casefold()
    if len(_statements(event.teaching)) != 1 or len(index[row]) != 1:
        return False
    if any(x in query for x in (";", "；", ",", "，", "\n")):
        return False
    return all(len(unit[key].strip()) > 1 and
               re.search(r"(?<!\w)" + re.escape(unit[key].casefold()) + r"(?!\w)", query)
               for key in ("subject", "relation"))


def recall_context(turn, data):
    if (not data or data.get("action") != "report" or data.get("cite")
            or turn.dialogue.pending or turn.dialogue.original or turn.dialogue.answers):
        return None
    intent = Intent.parse(data.get("intent"), turn.current, turn.history)
    if (not intent or intent.kind != "recall" or intent.binary or not intent.request
            or intent.update != "none" or intent.evidence == "rule" or intent.purpose == "citation"):
        return None
    events = [e for _, e in turn.dialogue.intents if e.teaching]
    if not events or any(e.update != "teach" or revision.MASK in e.teaching for e in events):
        return None
    lessons = [e.teaching for e in events]
    if sum(map(len, lessons)) > 24000:
        return None
    return lessons


async def whole(turn, data, text, lessons, ask, log):
    """Validate the exact full passage, before any single-clause shortening."""
    if len(text) > 2000 or languages.question_count(text) or any(
            rx.search(text) for rx in (_INTERNAL, _SOLICITS, _UNLICENSED)):
        return None
    rows = [i for i, lesson in enumerate(lessons) if text in lesson]
    if len(rows) != 1 or not g.unique(lessons[rows[0]], text):
        return None
    parts = _statements(text)
    original = _statements(lessons[rows[0]])
    if not any(original[i:i+len(parts)] == parts for i in range(len(original))):
        return None
    # The source is reconstructed from the projected lesson. Check every
    # sentence against retirement and replacement before binding the passage.
    if any(turn._retired(s, parts) or _superseded(s, parts, turn._evidence()) for s in parts):
        return None
    log["route"] = "passage"
    ctx = dict(question=turn.current, lessons=lessons, displayed=text,
               selection=dict(parts=[dict(answer=text, support=text)]))
    try:
        result = g.parse(await ask(g.messages(targeted.VERIFY, **ctx)), targeted.Checks)
    except LLMError as exc:
        log["error"] = scoped.failure(exc)
        return turn.hold
    log["checks"] = result.model_dump() if result else None
    if not result or not all(log["checks"].values()):
        log["reason"] = "passage_check"
        return turn.hold
    proposal = dict(action="report", intent=data["intent"], sources=[text], value=text)
    turn.reviewed_parts = (text, (text,))
    try:
        answer = turn.render(json.dumps(proposal, ensure_ascii=False))
    finally:
        turn.reviewed_parts = None
    return text if answer == text else turn.hold


async def review(turn, raw, ask, audit, index):
    study = audit.get("validation_study")
    data = _proposal(raw)
    log = audit["validation"] = {"route": "review"}
    probe = replace(turn)
    if not data:
        log["protocol_error"] = "invalid_action"
        answer = turn.hold
        result = dict(answer=answer, held=True, reason="invalid_action")
    else:
        answer, result = ablation.observe(probe, raw)
        if data.get("action") != "safety" and not probe.intent:
            log["protocol_error"] = "invalid_intent"
    # Adaptive now has a single explicit deterministic route upstream.
    fast = audit.get("engine") != budget.ADAPTIVE and fast_path(probe, data, answer, index)
    if study is not None:
        study.update(action_input=raw, native=result, simple=fast)
    if fast:
        log["route"] = "indexed"
        reply = ablation.observe(turn, raw)[0]
    else:
        reply = None
        lessons = recall_context(turn, data)
        if lessons:
            text = data.get("value", data.get("text"))
            if (isinstance(text, str) and "format" not in data and len(_statements(text)) > 1
                    and (not result["held"] or result.get("reason") in
                         {"direct_support", "missing_sources_or_text"})):
                reply = await whole(turn, data, text.strip(), lessons, ask, log)
            fmt = ListFormat.parse(data.get("format"))
            if fmt and len(fmt.items) > 1 and (not result["held"] or result.get("reason") in
                                               {"missing_sources_or_text", "list_support", "list_order"}):
                # Verify mapped values in question order, even for a native list
                # with superficially valid but semantically unrelated numbers.
                log["route"] = "collection"
                reply = await targeted.relocate(turn, raw, ask, audit, "collection", fmt)
        if reply is None:
            reply = await direct.review(turn, raw, ask, audit, index)
            first = audit["decisions"][-1]
            comparison = first.get("comparison") or {}
            # A veto of a shortened excerpt for incompleteness is not
            # permission to print it. Check the full, verbatim candidate as
            # a distinct output, only when all other judgments agree.
            if (lessons and reply == turn.hold and first.get("reason") == "comparison_failed"
                    and not result["held"] and result["answer"] == text
                    and first.get("format") == "text" and not first.get("whole_rule")
                    and comparison.get("scope_complete") is False
                    and all(comparison.get(k) for k in ("same_subject", "same_relation", "same_value"))
                    and budget.repair_once(audit, "whole")):
                preserved = await whole(turn, data, text, lessons, ask, log)
                if preserved is not None:
                    reply = preserved
    if reply == turn.hold:
        decisions = audit.get("decisions", [])
        log["hold_reason"] = (log.get("protocol_error") or log.get("reason")
                              or audit.get("relocation", {}).get("status")
                              or (decisions[-1].get("reason") if decisions else None)
                              or "action_guard")
    if study is not None:
        study["route"] = log["route"]
    return reply
