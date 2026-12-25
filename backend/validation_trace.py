"""Non-authoritative, request-local diagnostics for the synthetic journal only."""
from __future__ import annotations

from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass
from functools import wraps
import re

from pydantic import ValidationError


@dataclass
class _Observer:
    memory: object
    report: dict
    response: object = None
    candidate: object = None
    probe: object = None


_current = ContextVar("teaching_validation_observer", default=None)


def start(memory):
    state = None
    if hasattr(memory, "synthetic"):
        report = dict(version=1, parses=[], boundaries={}, native={"status": "not_observed"})
        memory.synthetic["validation"] = report
        state = _Observer(memory, report)
    return _current.set(state)


def stop(token):
    _current.reset(token)


def _optional(func):
    """Observations cannot abort or retry a production operation."""
    @wraps(func)
    def observe(*args, **kwargs):
        state = _current.get()
        if state is None:
            return
        try:
            func(state, *args, **kwargs)
        except Exception:
            state.report["incomplete"] = True
    return observe


@_optional
def boundary(state, name):
    state.report["boundaries"][name] = len(state.memory.attempts)


@_optional
def received(state, raw):
    # Hold only the most recent response for identity checking. Never put
    # the raw response or a validation exception in the persistent trace.
    state.response = raw


@_optional
def parsed(state, raw, schema, error=None, result=None):
    if raw is not state.response or raw is None:
        return  # local reconstructions are not independent model judgments
    event = dict(attempt=len(state.memory.attempts),
                 schema=schema.__module__.split(".")[-1] + "." + schema.__name__)
    if isinstance(error, ValidationError):
        event["status"] = "schema_error"
        event["issues"] = [
            dict(code=e["type"], field=e["loc"][0] if e["loc"] and
                 e["loc"][0] in schema.model_fields else "other")
            for e in error.errors(include_input=False, include_context=False,
                                  include_url=False)[:12]]
    elif error:
        event["status"] = error
    else:
        event["status"] = "ok"
        # Only fixed schema names and booleans, never model-provided keys or text.
        event["checks"] = {k: getattr(result, k) for k in schema.model_fields
                           if type(getattr(result, k)) is bool}
    state.report["parses"].append(event)


@_optional
def quote(state, reason, verdict=None, dropped=None):
    state.report["quotation"] = dict(
        reason=reason, quoted_only=verdict.quoted_only if verdict else None,
        proposed_ids=verdict.accepted if verdict else None, dropped=dropped or [])


@_optional
def proof_frame(state, expected, frame):
    state.report["proof_frame"] = dict(
        expected=expected, received=frame.family if frame else None,
        status=("invalid_frame" if not frame else
                "family_mismatch" if frame.family != expected else "matched"))


@_optional
def projection(state, turn, candidate):
    # After visibility, corrections and temporal masking, before review.
    ids = state.memory.lookup.get("projected_ids", [])
    known = dict(turn.dialogue.intents)
    rows = []
    for i, content in enumerate(turn.history, 1):
        event = known.get(i)
        text = event.teaching if event else content
        rows.append(dict(row=i, source=ids[i-1] if len(ids) == len(turn.history) else None,
                         update=event.update if event else "unannotated",
                         chars=len(text), masks=[list(m.span()) for m in re.finditer("▧+", text)]))
    state.report["projection"] = rows
    state.candidate = candidate
    state.probe = deepcopy(turn)


def _record_native(state, turn, answer, decision, origin):
    from backend.teaching_audit import _redact
    safe = _redact(answer)
    state.report["native"] = dict(status="observed", origin=origin,
                                  held=decision["held"], reason=decision.get("reason"),
                                  guard=turn.guard_reason, intent_valid=turn.intent is not None,
                                  answer=safe, altered=safe != answer)


@_optional
def native(state, turn, raw, answer, decision):
    if state.candidate is raw and state.report["native"]["status"] == "not_observed":
        _record_native(state, turn, answer, decision, "existing_probe")


@_optional
def complete_native(state):
    # Some routes skip the ordinary probe. Only render a detached turn,
    # with no client, storage or access to the live turn. Never feed it back.
    from backend.knowledge import ablation
    from backend.teaching_actions import _proposal
    probe, raw = state.probe, state.candidate
    state.probe = state.candidate = None
    if probe is None or state.report["native"]["status"] != "not_observed":
        return
    if not _proposal(raw):
        state.report["native"] = {"status": "invalid_action"}
        return
    answer, decision = ablation.observe(probe, raw)
    _record_native(state, probe, answer, decision, "isolated_render")


@_optional
def summarize(state, name, turn, reply):
    state.report.setdefault("held", {})[name] = reply == turn.hold


@_optional
def finish(state, memory, event):
    if state.memory is not memory:
        return
    lookup = state.memory.lookup
    change = lookup.get("revision", {})
    proof = lookup.get("proof", {})
    checks = lookup.get("validation", {})
    if lookup.get("evidence_revision") == 1:
        state.report["version"] = 3 if lookup.get("proof_revision") == 1 else 2
        if state.report["version"] == 3:
            state.report["confirmation"] = lookup.get("confirmation", {})
        partition = lookup.get("current_evidence", {})
        state.report["current"] = {k: v for k, v in partition.items()
                                   if k in {"status", "spans", "checks", "first_row",
                                            "count", "writable_candidate", "request_alignment"}}
        state.report["proof_detail"] = {k: v for k, v in proof.items()
            if k in {"binding", "local_binding", "binding_failure", "failed_premise",
                     "bound", "subject_checks", "failed_checks", "policy", "premises",
                     "failure", "failure_row", "scope_span", "no_proof", "variable_spans"}}
    if lookup.get("edit_stage"):
        state.report["edit_stage"] = lookup["edit_stage"]
        state.report["edit_revision"] = lookup.get("edit_revision")
        state.report["edit_links"] = lookup.get("edit_links", {})
    if lookup.get("integration_revision"):
        state.report["integration_revision"] = lookup["integration_revision"]
    if lookup.get("alignment_revision"):
        state.report["alignment_revision"] = lookup["alignment_revision"]
        state.report["alignment"] = lookup.get("alignment", {})
    if lookup.get("local_revision"):
        state.report["local_revision"] = lookup["local_revision"]
    if lookup.get("routing_revision"):
        state.report["routing_revision"] = lookup["routing_revision"]
        state.report["request_route"] = lookup.get("request_route", {})
    if lookup.get("view_revision"):
        state.report["view_revision"] = lookup["view_revision"]
        state.report["answer_rows"] = lookup.get("answer_rows", {})
    if lookup.get("applied_revision"):
        state.report["applied_revision"] = lookup["applied_revision"]
    if lookup.get("guard_revision"):
        state.report["guard_revision"] = lookup["guard_revision"]
        state.report["binding_revision"] = lookup.get("binding_revision")
        state.report["unresolved_fields"] = lookup.get("unresolved_fields", [])
    if lookup.get("draft_stage"):
        state.report["draft_stage"] = lookup["draft_stage"]
        state.report["draft_revision"] = lookup.get("draft_revision")
        state.report["draft"] = {k: value for k, value in lookup.get("draft", {}).items()
                                 if k in {"status", "items", "reviews", "failure",
                                          "failed_item", "preserved", "reason", "local", "relations"}}
    state.report["attempts"] = []
    previous = 0
    for stage, end in [*state.report["boundaries"].items(), ("unfinished", len(memory.attempts))]:
        for i in range(previous, end):
            state.report["attempts"].append(dict(
                attempt=i+1, stage=stage, elapsed_ms=memory.attempts[i].get("elapsed_ms")))
        previous = end
    state.report["gates"] = {
        key: {k: v for k, v in lookup[key].items() if k in {
            "status", "label", "reason", "hold_reason", "checks", "qualified", "route",
            "requests", "reviews", "selection_spans", "edit", "field_roles",
            "failed_part", "failed_quote", "failure", "field_checks",
            "rendered", "previous", "masked", "ambiguous", "historical_fields", "classified",
            "hide", "target", "source_masks", "accepted_spans", "quotation_segments",
            "reported_checks", "time_checks", "dispute_state", "source_checks", "spans"}}
        for key in ("validation", "proof", "revision", "time_view", "selection", "relocation",
                    "direct", "context_check") if isinstance(lookup.get(key), dict)}
    state.report["readers"] = [
        {k: v for k, v in decision.items() if k in {
            "action", "reason", "review", "review_span", "candidate_span", "rendered",
            "match", "comparison", "issue", "proposed_span", "answer_in_quote", "citations"}}
        for decision in lookup.get("decisions", [])]
    state.report["result"] = dict(
        event=event, outcome=checks.get("outcome"), route=checks.get("route"),
        earlier_hold=checks.get("hold_reason"), proof=proof.get("status"),
        update=change.get("status"), disputed=change.get("dispute_state"),
        excluded=change.get("exclude", False), display=lookup.get("display"),
        technical_attempts=[i for i, a in enumerate(state.memory.attempts, 1)
                            if a.get("error_category") or a.get("status") not in (200, None)])


@_optional
def binding(state, frame, sources):
    """Offsets in the selected original sentences. No untrusted model prose."""
    def locate(s, part):
        start = s.find(part)
        if not part or start < 0 or s.find(part, start+1) >= 0:
            return None
        return [start, start + len(part)]

    state.report["binding"] = dict(
        parts=[locate(sources[1] if frame.family == "R3" and i == 2 else sources[0], part)
               for i, part in enumerate(frame.parts)],
        premises=[locate(s, p) for s, p in zip(sources[1:], frame.premises)],
        nodes=[[locate(s, token) for s in sources] for token in frame.nodes],
        rule_subjects=[locate(p, t) for p, t in zip(frame.parts, getattr(frame, "rule_subjects", []))],
        fact_subjects=[locate(p, t) for p, t in zip(sources[1:], getattr(frame, "fact_subjects", []))])


@_optional
def claim(state, text):
    from backend.teaching_audit import _redact
    safe = _redact(text)
    state.report["proposed_claim"] = dict(text=safe, altered=safe != text)


@_optional
def sentence_map(state, events):
    from backend.teaching_actions import _statements
    rows = []
    for row, event in events:
        cursor = 0
        for sentence in _statements(event.teaching):
            start = event.teaching.index(sentence, cursor)
            cursor = start + len(sentence)
            rows.append(dict(row=row, start=start, end=cursor))
    state.report["sentences"] = rows
