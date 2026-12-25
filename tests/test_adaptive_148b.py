"""Correction boundaries and projected teaching only, synthetic contracts."""
import asyncio
import json

import pytest

from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from backend.knowledge import budget, presentation, revision
from backend.models import TeachingMemoryRecord
from backend.teaching_followups import Dialogue
from tests.test_adaptive_145 import fixture, action
from tests.test_adaptive_148 import verdict
from backend.teaching_intent import Intent
from tests.test_adaptive_145b import Checks, turn_for, audit, prepare


def log(stage="fields"):
    return dict(audit(), edit_stage=stage, recall_revision=3, evidence_revision=1,
                proof_revision=1)


def approval(**kwargs):
    return dict(dict(authorized=True, unique=True, independent=True, whole=False,
                     form="single", value="19:45", same_field=True, complete_value=True,
                     subject="Vera"), **kwargs)


def write(*, stage="fields", proposal="19:45", decision="19:45", review=None,
          text="Correct Vera's start from 15:00 to 19:45."):
    t = turn_for(text, "Vera starts at 15:00. The venue is Pine.")
    t.intent = Intent("none", "", "correct", text, True, True, retired="15:00",
                      replacement=proposal, scope="Vera")
    a = log(stage)
    ask = Checks(dict(act="correct", row=1, old="15:00", new=decision, cue="Correct"),
                 approval() if review is None else review)
    result = prepare(t, ask, a)
    assert len(ask.calls) == 2
    return result, t, a["revision"], ask


@pytest.mark.parametrize("stage", ["write", "fields"])
@pytest.mark.parametrize("decision", ["19:45", "from 15:00 to 19:45"])
def test_verified_value_and_location(stage, decision):
    change, t, rec, ask = write(stage=stage, decision=decision)
    assert change.status == "active" and t.intent.replacement == "19:45"
    assert t.history[0][slice(*change.hide)] == "15:00"
    assert rec["edit"]["narrowed"] == (decision != "19:45")
    assert t.current[slice(*rec["edit"]["subject"])] == "Vera"
    assert "19:45" not in json.dumps(rec)
    assert ask.calls[-1][0] == revision.EDIT_VERIFY


@pytest.mark.parametrize("edit", [dict(same_field=False), dict(complete_value=False),
                                  dict(form="unclear"), dict(value="Vera"),
                                  dict(value="15:00"), dict(value="19"), dict(value=""),
                                  dict(authorized=False), dict(unique=False),
                                  dict(independent=False)])
def test_no_guess_on_bad_edit(edit):
    change, t, rec, _ = write(review=approval(**edit))
    assert change.status == "unresolved" and not t.intent.teaching
    assert "accepted" not in rec["edit"]


def test_no_legacy_authorization_in_write_mode():
    old = dict(authorized=True, unique=True, independent=True, whole=False)
    assert write(review=old)[0].status == "unresolved"
    result, _, rec, ask = write(stage="trace", review=old)
    assert result.status == "active" and rec["edit"]["agreement"]
    assert ask.calls[-1][0] == revision.VERIFY


def test_interval_preserved():
    interval = "19:45 to 20:30"
    result, t, _, _ = write(decision=interval, proposal=interval,
                            text="Correct Vera's slot to 19:45 to 20:30.",
                            review=approval(form="interval", value=interval))
    assert result.status == "active" and t.intent.replacement == interval


def test_cannot_misstore_change_as_single_value():
    bad = "from 15:00 to 19:45"
    assert write(decision=bad, review=approval(value=bad))[0].status == "unresolved"
    assert write(decision=bad, review=approval(value=bad, form="interval"))[0].status == "unresolved"


def test_no_subject_from_new_or_unrelated_value():
    assert "subject" not in write(review=approval(subject="Pine"))[2]["edit"]
    assert "subject" not in write(review=approval(subject="19:45"))[2]["edit"]


def read_setup(policy="b", stage="fields", hide_name=False, status="active", parent=41):
    change, edit, meta, _ = write()
    original = edit.history[0].replace("15:00", "▧"*5)
    if hide_name:
        original = original.replace("Vera", "▧"*4)
    t = fixture("Whose start was corrected, and what is the new time?",
                original, edit.current, strategy=policy)
    t.dialogue = Dialogue(intents=(t.dialogue.intents[0], (2, edit.intent)))
    engine = create_engine("sqlite://")
    TeachingMemoryRecord.__table__.create(engine)
    meta.update(status=status, target=parent)
    with Session(engine) as db:
        db.add(TeachingMemoryRecord(message_id=57, source_digest="x", attempts="[]",
                                    retrieval=json.dumps(dict(revision=meta))))
        db.flush()
        links = revision.projected_edits(db, [41, 57], t.dialogue)
    a = log(stage)
    a.update(projected_ids=[41, 57], edit_links=links)
    a["language"]["shape"] = "multiple"
    raw = action(t, text="opaque draft sentinel", sources=[original, edit.current])
    parts = [dict(request="Whose", support=edit.current, answer="Vera"),
             dict(request="new time", support=edit.current, answer="19:45")]
    return t, raw, a, dict(focus="fact", parts=parts)


def run(t, raw, a, *responses):
    ask = Checks(*responses)
    reply = asyncio.run(presentation.review(t, raw, ask, a, {}))
    assert not ask.items
    return reply, ask.calls


def fields(**changes):
    return verdict(**dict(dict(current_values=True, correct_roles=True, explicit_links=True),
                          **changes))


@pytest.mark.parametrize("policy", ["a", "ab", "b"])
def test_corrected_subject_is_not_the_replacement(policy):
    t, raw, a, plan = read_setup(policy)
    reply, calls = run(t, raw, a, plan, fields())
    assert reply == "Vera · 19:45"
    assert a["relocation"]["field_roles"] == ["subject", "replacement"]
    assert "opaque draft sentinel" not in json.dumps(calls)
    assert budget.reusable(a, reply, "en")
    a["edit_links"].clear()
    assert not budget.reusable(a, reply, "en")


def test_unchanged_attribute_is_from_original():
    t, _, a, plan = read_setup()
    t.current = "Which venue and what new time?"
    plan["parts"][0] = dict(request="venue", support="The venue is Pine.", answer="Pine")
    raw = action(t, text="opaque draft sentinel", sources=list(t.history))
    reply, _ = run(t, raw, a, plan, fields())
    assert reply == "Pine · 19:45"
    assert a["relocation"]["field_roles"] == ["teaching", "replacement"]


@pytest.mark.parametrize("kwargs", [dict(parent=999), dict(hide_name=True),
                                    dict(status="withdrawn"), dict(stage="write"),
                                    dict(stage="trace")])
def test_missing_parent_mask_and_stage_cannot_grant_subject(kwargs):
    t, raw, a, plan = read_setup(**kwargs)
    reply, _ = run(t, raw, a, plan)
    assert reply == t.hold and a["relocation"]["status"] == "replacement_guard"
    assert a["relocation"]["failed_part"] == 1


@pytest.mark.parametrize("bad", ["15:00", "start", "from 15:00 to 19:45"])
def test_no_old_value_or_instruction_as_target(bad):
    t, raw, a, plan = read_setup()
    plan["parts"][0]["answer"] = bad
    reply, _ = run(t, raw, a, plan)
    assert reply == t.hold and a["relocation"]["failure"] == "not_authorized_field"


@pytest.mark.parametrize("bad", [fields(correct_roles=False), fields(current_values=False),
                                fields(explicit_links=False), verdict(), {}])
def test_edit_requires_all_independent_checks(bad):
    t, raw, a, plan = read_setup()
    reply, _ = run(t, raw, a, plan, bad)
    assert reply == t.hold and "validated_output" not in a
    assert not t.reviewed_parts and "repair_stage" not in a


@pytest.mark.parametrize("prefix", ["the interval ", "l'intervallo ", ""])
def test_explicit_range_framing_preserves_both_endpoints(prefix):
    interval = "15:00 to 19:45"
    changed, t, _, _ = write(decision=interval, proposal=prefix + interval,
                             text="Correct Vera's new shift to " + prefix + interval + ".",
                             review=approval(form="interval", value=interval))
    assert changed.status == "active" and t.intent.replacement == interval


def test_repeated_subject_in_original_binding():
    original = "Lena manages the workshop. Lena booked room Dune."
    current = "Correct Lena's booking from Dune to Grove."
    t = turn_for(current, original)
    a = log()
    op = prepare(t, Checks(dict(act="correct", row=1, old="Dune", new="Grove", cue="Correct"),
                           approval(value="Grove", subject="Lena")), a)
    assert op.status == "active"
    assert a["revision"]["edit"]["original_subject"][0] == original.rindex("Lena")


@pytest.mark.parametrize("approved", [True, False])
def test_point_cannot_be_revived_outside_approved_range(approved):
    t, _, a, plan = read_setup()
    from dataclasses import replace
    interval = "15:00 to 19:45"
    fact = "Correct Vera's slot to " + interval + "."
    t.history = (t.history[0], fact)
    edit = replace(t.dialogue.intents[-1][1], teaching=fact, replacement=interval)
    t.dialogue = Dialogue(intents=(t.dialogue.intents[0], (2, edit)))
    a["edit_links"]["2"].update(value=revision.value_span(fact, interval), interval=approved)
    for part in plan["parts"]:
        part["support"] = fact
    plan["parts"][1]["answer"] = interval
    raw = action(t, text="draft", sources=list(t.history))
    reply, _ = run(t, raw, a, plan, *([fields()] if approved else []))
    assert reply == ("Vera · " + interval if approved else t.hold)
    assert t._retired("15:00", ["Vera", interval], intervals=frozenset({2}))
    assert t._retired(interval+" · 15:00", ["Vera", interval], intervals=frozenset({2}))
    assert not t.verified_intervals
