"""Opt-in V11 answer validation study. Private traces stay in the test DB.

The paired observation renders the same proposal on a fresh turn with the
same frozen dialogue. It never commits state, sends a request or grants access.
"""
from dataclasses import replace

from backend import validation_trace
from backend.knowledge import direct, grounding, revision
from backend.teaching_actions import _proposal


def simple(turn, data, answer, index):
    """Only accept a native, uniquely cited, literal single value."""
    intent = turn.intent
    if (not intent or not data or data.get("action") != "report"
            or intent.update != "none" or intent.kind != "recall" or intent.binary
            or intent.evidence == "rule" or intent.purpose == "citation"
            or turn.dialogue.pending or turn.dialogue.original or turn.dialogue.answers
            or turn.question or answer == turn.hold or revision.MASK in answer
            or data.get("cite") or "format" in data or turn.verified_format != "value"
            or data.get("value") != answer or not answer.strip()):
        return False
    sources = data.get("sources")
    if not isinstance(sources, list) or len(sources) != 1 or not isinstance(sources[0], str):
        return False
    quote = sources[0]
    if not grounding.unique(quote, answer):
        return False
    matches = [(i, event) for i, event in turn.dialogue.intents if answer in event.teaching]
    if len(matches) != 1:
        return False
    row, event = matches[0]
    if (event.update != "teach" or revision.MASK in event.teaching
            or not grounding.unique(event.teaching, quote)
            or not grounding.unique(event.teaching, answer)):
        return False
    # Do not fast-track conditional, attributed, uncertain or negative units.
    for unit in index.get(row, ()):
        if answer not in event.teaching[unit["start"]:unit["end"]]:
            continue
        roles = unit.get("roles", {})
        if (unit["qualified"] or roles.get("negative") or roles.get("kind", "fact") != "fact"
                or roles.get("stance", "asserted") != "asserted"):
            return False
    return True


def observe(turn, raw):
    decision = {}
    turn.recall_trace = decision
    try:
        answer = turn.render(raw)
    finally:
        turn.recall_trace = None
    if revision.MASK in answer:
        answer = turn.hold
        turn.question = None
        decision["reason"] = "hidden_value"
    decision["answer"] = answer
    decision["held"] = answer == turn.hold
    if decision["held"]:
        decision.setdefault("reason", "model_hold" if (_proposal(raw) or {}).get("action") == "hold"
                            else "action_guard")
    validation_trace.native(turn, raw, answer, decision)
    return answer, decision


async def review(turn, raw, ask, audit, index):
    trace = audit["validation_study"]
    profile = trace["profile"]
    data = _proposal(raw)
    trace["action_input"] = raw
    # No conclusions, intent or follow-up flags flow back from this observation.
    probe = replace(turn)
    answer, result = observe(probe, raw)
    fast = simple(probe, data, answer, index)
    trace.update(native=result, simple=fast)
    if profile == "core" or (profile == "lean" and fast):
        trace["route"] = "native"
        return observe(turn, raw)[0]
    trace["route"] = "review"
    return await direct.review(turn, raw, ask, audit, index)
