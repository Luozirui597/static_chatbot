"""Read-only engineering checks with synthetic teacher statements and fixed replies."""
import asyncio
import json

import pytest

from backend.knowledge import budget, candidate, languages, presentation
from backend.teaching_intent import Intent
from tests.test_adaptive_145 import action, fixture
from tests.test_adaptive_145b import Checks
from tests.test_adaptive_148b import log, read_setup


S = "Jan provides the paper. Olive lends a pencil, not a brush."
Q = "What do Jan and Olive provide?"
D = "Jan supplies paper. Olive lends a pencil, not a brush."


def item(request, quote=None, row=1):
    return dict(request=request, refs=[] if not quote else [dict(row=row, quote=quote)])


def plan(*items):
    return dict(status="direct", items=list(items) or [item("Jan", S), item("Olive", S)])


def verdict(text=D, **changes):
    return dict(dict(direct=True, bound=True, complete=True, faithful=True,
                     unambiguous=True, declarative=True, format_ok=True, ready=True,
                     segments=[dict(text=text, items=[1, 2])], issues=[]), **changes)


def setup(policy="b", source=S, question=Q, draft=D):
    t = fixture(question, source, strategy=policy)
    a = log()
    a.update(draft_stage="full", draft_revision=1, memory_mode="session", projected_ids=[17])
    a["language"]["shape"] = "multiple"
    return t, action(t, text=draft, sources=[source]), a


def run(t, raw, a, *items):
    client = Checks(*items)
    answer = asyncio.run(presentation.review(t, raw, client, a, {}))
    assert not client.items
    assert not t.checked_candidate and not t.verified_intervals
    return answer, client.calls


def display(t, reply, a):
    return asyncio.run(presentation.display(t, reply, t.language, Checks(), a))


@pytest.mark.parametrize("policy", ["a", "b", "ab"])
def test_blind_read_and_verbatim_preservation(policy):
    t, raw, a = setup(policy)
    answer, calls = run(t, raw, a, plan(), verdict())
    assert D not in json.dumps(calls[0][1]) and calls[1][1]["display"] == D
    assert D not in json.dumps(a) and S not in json.dumps(a)
    assert answer == display(t, answer, a) == D and a["draft"]["preserved"]
    assert not t.conclusion and not t.question and not t.proof_family


@pytest.mark.parametrize("change", ["reply", "target", "projection", "strategy", "memory",
                                     "authority", "history", "question", "version", "mask"])
def test_changed_output_invalidates(change):
    t, raw, a = setup()
    reply, _ = run(t, raw, a, plan(), verdict())
    if change == "reply":
        reply = reply.rstrip(".") + " and a brush."
    elif change == "target":
        t.language = "fr"
    elif change == "projection":
        a["projected_ids"] = []
    elif change == "strategy":
        t.strategy = "ab"
    elif change == "memory":
        a["memory_mode"] = "disabled"
    elif change == "authority":
        del a["draft"]
    elif change == "history":
        t.dialogue = fixture(Q, "Jan does not supply paper.").dialogue
    elif change == "question":
        t.current = "Another question"
    elif change == "version":
        a["revision"] = dict(status="pending")
    else:
        a["edit_links"] = {"2": {"value": [1, 3]}}
    assert display(t, reply, a) == languages.TEMPLATES[t.language][1]
    assert a["validation"]["hold_reason"] == "draft_invalidated"


@pytest.mark.parametrize("bad", [
    {}, dict(status="blocked", items=[]), dict(status="ambiguous", items=[]),
    plan(item("Olive", "A fabricated sentence.")), plan(item("Jan", S, 2)),
    plan(item("Other", S)), plan(item("Jan")), plan(item("Olive", "penci")),
])
def test_cannot_create_authority_from_candidate(bad):
    t, raw, a = setup()
    answer, calls = run(t, raw, a, bad)
    assert answer == t.hold and len(calls)==1 and "validated_output" not in a


@pytest.mark.parametrize("bad", [
    {}, verdict(bound=False), verdict(issues=[dict(item=1, issue="unsafe")]),
    verdict(segments=[]), verdict(segments=[dict(text=D, items=[1])]),
    verdict(segments=[dict(text=D.split(".")[0], items=[1, 2])]),
    verdict(segments=[dict(text=D, items=[1, 1, 2])]),
    verdict(segments=[dict(text=D, items=[1, 2, 3])]),
    verdict(segments=[dict(text=D, items=[])]),
    verdict(complete=False, issues=[dict(item=3, issue="missing_context")]),
    verdict(direct=False, issues=[dict(item=1, issue="not_direct")]),
    verdict(faithful=False, issues=[dict(item=2, issue="wrong_polarity")]),
    verdict(complete=False, faithful=False, issues=[dict(item=1, issue="missing_owner")]),
    verdict(unambiguous=False, issues=[dict(item=1, issue="ambiguous")]),
])
def test_negative_or_incomplete_verdict_is_final(bad):
    t, raw, a = setup()
    answer, calls = run(t, raw, a, plan(), bad)
    assert answer == t.hold and len(calls)==2 and "repair_stage" not in a


@pytest.mark.parametrize("draft", ["Jan supplies 17 sheets.", "[inferred] A pencil.",
                                    "Jan gives paper. Tell me more.", "▧", "Can you teach me?"])
def test_hard_guard_precedes_display(draft):
    t, raw, a = setup(draft=draft)
    answer, _ = run(t, raw, a, plan())
    assert answer == t.hold and a["draft"]["status"]=="text_guard"


@pytest.mark.parametrize("absent", [[2], [], [1], [1, 2], [2, 2], None])
def test_mixed_known_and_unavailable(absent):
    s = "Jan supplies paper."
    x = "Jan supplies paper. I cannot confirm what Olive provides."
    t, raw, a = setup(source=s, draft=x)
    check = verdict(x) if absent is None else verdict(x, absent=absent)
    answer, _ = run(t, raw, a, plan(item("Jan", s), item("Olive")), check)
    if absent != [2]:
        assert answer == t.hold
        return
    assert display(t, answer, a) == x
    assert a["draft"]["items"][1]["missing"]


def test_no_correction_instruction_as_fact():
    t, raw, a, _ = read_setup()
    a["draft_stage"] = "full"
    answer, _ = run(t, raw, a, plan(item("Whose", t.history[1], 2)))
    assert answer == t.hold and a["draft"]["failure"] == "correction_role"


def test_correction_subject_and_new_value():
    t, _, a, _ = read_setup()
    a["draft_stage"] = "full"
    x = "Vera starts at 19:45."
    answer, _ = run(t, action(t, text=x, sources=[t.history[1]]), a,
                    plan(item("Whose", "Vera", 2), item("new time", "19:45", 2)), verdict(x))
    assert display(t, answer, a) == x


@pytest.mark.parametrize("reserved", [True, False])
def test_only_reviewed_context_and_shared_budget(reserved):
    t, raw, a = setup(draft="Paper and a pencil.")
    if reserved:
        budget.repair_once(a, "connection")
    bad = verdict(complete=False, issues=[dict(item=2, issue="missing_contrast")])
    answer, calls = run(t, raw, a, plan(), bad, *([] if reserved else [verdict(S)]))
    if reserved:
        assert answer == t.hold and a["repair_stage"] == "connection"
    else:
        assert calls[-1][1]["display"] == answer == S
        assert not a["draft"]["preserved"] and a["repair_stage"] == "draft_context"


def test_target_prose_rechecked_and_bound():
    t, raw, a = setup()
    t.language = "es"
    a["language"].update(target="es", requested="es")
    x = "Jan aporta el papel. Olive presta un lápiz, no un pincel."
    answer, calls = run(t, raw, a, plan(), verdict(ready=False), dict(text=x),
                        dict(language=True, faithful=True, same_act=True, issue="ok"), verdict(x))
    assert display(t, answer, a) == x == calls[-1][1]["display"]


@pytest.mark.parametrize("opts", [dict(binary=True), dict(evidence="rule"),
                                  dict(purpose="citation"), dict(purpose="presentation"),
                                  dict(kind="relation")])
def test_specialized_routes_not_reclassified(opts):
    t, raw, a = setup()
    data = json.loads(raw)
    intent = Intent.parse(dict(data["intent"], **opts), Q, t.history)
    assert not candidate.eligible(t, data, intent, a, {})


@pytest.mark.parametrize("flag", [None, False, True])
def test_copied_embedded_match_needs_lexical_confirmation(flag):
    source = "申请表在档案柜里。"
    t, raw, a = setup(source=source, draft=source)
    check = verdict(source, segments=[dict(text=source, items=[1])])
    if flag is not None:
        check.update(lexical_only=flag)
    answer, calls = run(t, raw, a, plan(item("Jan", source)), check)
    assert calls[-1][1]["lexical_markers"] == [[1, 2]]
    assert answer == (source if flag else t.hold)


@pytest.mark.parametrize("text,reason", [
    ("请补充细节。", "solicitation"), ("确认一下？", "question"),
    ("请你说明。", "solicitation"), ("经理请补充日期。", "solicitation"),
    ("因此结论成立。", "inference"), ("Seven or 17.", "unsupported_number")])
def test_guard_details(text, reason):
    assert candidate._guard(text, ("申请表在档案柜里。",)) == reason


def test_short_value_with_uncertain_scope_only_on_full_stage():
    t, raw, a = setup()
    data = json.loads(raw)
    data["value"] = data.pop("text")
    intent = Intent.parse(data["intent"], Q, t.history)
    a["language"]["shape"] = "single"
    assert not candidate.eligible(t, data, intent, a, {})
    a.update(risk=dict(level="high", reason="uncertain_scope"))
    assert candidate.eligible(t, data, intent, a, {})
    a["draft_stage"] = "fields"
    assert not candidate.eligible(t, data, intent, a, {})


def test_invalidated_revision():
    t, raw, a = setup()
    reply, _ = run(t, raw, a, plan(), verdict())
    a["draft_revision"] += 1
    assert display(t, reply, a) == languages.TEMPLATES[t.language][1]
