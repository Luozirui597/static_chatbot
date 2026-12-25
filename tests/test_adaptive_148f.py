"""Synthetic checks for the current-only correction view."""
from dataclasses import replace
import json

import pytest

from backend import config
from backend.knowledge import applied, budget
from backend.knowledge.units import MASK
from backend.teaching_memory import _Excerpt
from tests.test_adaptive_145 import action
from tests.test_adaptive_148b import approval
from tests.test_adaptive_148c import display, item, plan, run, verdict
from tests.test_adaptive_148e import source_view
from tests.test_validation_trace import ACK, LANG, db_env, run_case


def narrow(t, a):
    a.update(view_revision=1, applied_revision=2, draft_stage="full", draft_revision=2)
    index = {1: [1], 2: [2]}
    rows, t.dialogue = applied.project(a, [_Excerpt(x) for x in t.history], t.dialogue, index)
    t.history = tuple(r.content for r in rows)
    assert index == {1: [1]}
    assert t.history[1] == t.dialogue.intents[1][1].teaching


@pytest.mark.parametrize("policy", ["a", "b", "ab"])
def test_exact_offsets_for_both_readers(policy):
    t, _, a, _ = source_view(policy=policy)
    before = t.dialogue
    original = t.history[1]
    narrow(t, a)
    assert before.intents[1][1].teaching == original and "15:00" in original
    assert t.history[1].replace(MASK, "") == "Vera19:45"
    assert t._retired("15:00", ["Vera", "15:00"])
    x = "Vera starts at 19:45."
    answer, calls = run(t, action(t, text=x, sources=["19:45"]), a,
                        plan(item("Whose", "Vera", 2), item("new time", "19:45", 2)), verdict(x))
    assert display(t, answer, a) == x
    assert len(calls) == 2 and "15:00" not in json.dumps(calls)
    for part, text in zip(a["draft"]["items"], ("Vera", "19:45")):
        assert original[slice(*part["sources"][0]["span"])] == text
    budget.bind(a, x, "en")
    assert budget.reusable(a, x, "en")
    a["answer_rows"].clear()
    assert not budget.reusable(a, x, "en")


@pytest.mark.parametrize("case", ["missing", "wrong", "withdraw", "no_parent", "interval", "hidden_subject"])
def test_no_unapproved_fragment(case):
    t, _, a, _ = source_view(parent=999 if case == "no_parent" else 41)
    (i, e), (j, u) = t.dialogue.intents
    link = a["edit_links"]["2"]
    if case == "missing":
        a["edit_links"].clear()
    if case == "wrong":
        link["value"] = [1, 2]
    if case == "withdraw":
        u = replace(u, update="withdraw")
    if case == "hidden_subject":
        e = replace(e, teaching=e.teaching.replace("Vera", MASK * 4))
    if case == "interval":
        text = "from 15:00 until 19:45"
        u = replace(u, teaching="Set " + text + ".", replacement=text)
        link.update(interval=True, value=[4, 4+len(text)])
        link.pop("subject")
        t.history = (e.teaching, u.teaching)
    t.dialogue = replace(t.dialogue, intents=((i, e), (j, u)))
    narrow(t, a)
    got = t.history[1].replace(MASK, "")
    if case == "interval":
        assert got == text
    elif case in ("hidden_subject", "no_parent"):
        assert got == "19:45"
    else:
        assert not got and not applied.context(a, t.dialogue)


@pytest.mark.parametrize("case", ["ok", "different_length", "outside", "unmasked", "ambiguous", "invalid"])
def test_chained_slot_never_looks_up_an_invisible_parent(case):
    t, _, a, _ = source_view()
    first, second = [e for _, e in t.dialogue.intents]
    start = first.teaching.index(MASK)
    slot = dict(row=1, span=[start, start+5])
    a.update(view_revision=1, applied_revision=2)
    a["edit_links"]["2"]["slot"] = slot
    edit = dict(old=a["edit_links"]["2"]["value"], same_field=True, complete_value=True)
    applied.carry(a, applied.context(a, t.dialogue), [41, 57], 2, edit)
    assert edit["origin"] == dict(source=41, span=slot["span"])
    entry = dict(edit=edit, checks=dict(authorized=True, unique=case!="ambiguous", whole=True),
                 target=57, hide=[])
    if case == "unmasked":
        first = replace(first, teaching=first.teaching.replace(MASK, "X"))
    if case == "different_length":
        second = replace(second, retired="earlier")
    if case == "invalid":
        edit["origin"]["span"] = [0, 999]
    link = a["edit_links"]["2"] = dict(value=edit["old"], interval=False)
    applied.restore_slot(link, entry, [42 if case == "outside" else 41, 88], 2, {1: first})
    d = replace(t.dialogue, intents=((1, first), (2, second)))
    got = applied.context(a, d)["applied_changes"][2]
    assert got.get("slot") == (slot if case in ("ok", "different_length") else None)


@pytest.mark.parametrize("mode",["agent","session"])
@pytest.mark.parametrize("policy",["a","b","ab"])
def test_verified_effect_in_generation_without_extra_calls(db_env,monkeypatch,mode,policy):
    monkeypatch.setattr(config,"TEACHING_EDIT_STAGE","fields")
    monkeypatch.setattr(config,"TEACHING_DRAFT_STAGE","current")
    teacher="The rover is blue. Its label is Lake."
    update="Correct the rover from blue to grey."
    query="What is the current colour?"
    action=dict(action="ack",intent=dict(kind="none",update="correct",retired="blue",
                                        replacement="grey",no_ask=True,no_infer=True))
    hold=dict(action="hold",intent=dict(kind="recall",request=query,update="none",
                                        no_ask=True,no_infer=True))
    outputs=[LANG,ACK,dict(observation=True),LANG,action,
             dict(act="correct",row=1,old="blue",new="grey",cue="Correct"),
             approval(value="grey",subject="rover"),LANG,hold]
    calls,msg,records,facts=run_case(outputs,mode,policy,[teacher,update,query])
    assert len(calls)==len(outputs) and "v14.8F" in msg[-1][2]
    payload=json.loads(json.loads(calls[-1])[1]["content"])
    assert payload["applied_changes"]=={"2":dict(value="grey",form="single",subject="rover",
                                                  slot=dict(row=1,span=[13,17]))}
    assert records[-1][1]["edit_links"]["2"]["slot"]["row"]==1
    assert "grey" not in json.dumps(records[-1][1]["edit_links"])
    assert "blue" not in json.dumps(payload) and "Correct" not in json.dumps(payload["messages"])
    assert payload["messages"][1]["content"].replace(MASK, "") == "rovergrey"
    assert "blue" in calls[-3]  # independent write review sees the complete request
    assert records[-1][1]["view_revision"] == 1


def test_annotation_never_reopens_masked_operation():
    t, _, a, _ = source_view()
    t.history = (t.history[0], t.history[1].replace("19:45", MASK * 5))
    narrow(t, a)
    assert not t.history[1] and not applied.context(a, t.dialogue)


@pytest.mark.parametrize("mode", ["agent", "session"])
def test_repeated_correction_keeps_original_write_context(db_env, monkeypatch, mode):
    monkeypatch.setattr(config, "TEACHING_EDIT_STAGE", "fields")
    monkeypatch.setattr(config, "TEACHING_DRAFT_STAGE", "current")
    messages = ["The rover is blue. Its label is Lake.", "Correct the rover from blue to grey.",
                "Correct the rover from grey to yellow.", "What colour is the rover?"]
    outputs = [LANG, ACK, dict(observation=True)]
    for i, (old, new) in enumerate([("blue", "grey"), ("grey", "yellow")], 1):
        outputs.extend([LANG, dict(action="ack", intent=dict(
            kind="none", update="correct", retired=old, replacement=new, no_ask=True, no_infer=True)),
            dict(act="correct", row=i, old=old, new=new, cue="Correct"),
            approval(value=new, subject="rover", whole=(i == 2))])
    outputs.extend([LANG, dict(action="hold", intent=dict(
        kind="recall", request=messages[-1], update="none", no_ask=True, no_infer=True))])
    calls, _, records, _ = run_case(outputs, mode, "b", messages)
    assert messages[1] in calls[-3] and messages[1] not in calls[-5]
    payload = json.loads(json.loads(calls[-1])[1]["content"])
    assert "blue" not in str(payload) and "grey" not in str(payload)
    effect, = payload["applied_changes"].values()
    assert effect == dict(value="yellow", form="single", slot=dict(row=1, span=[13, 17]))
