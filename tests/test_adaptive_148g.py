"""Synthetic checks for V14.8G request boundaries and direct evidence."""
import json
from dataclasses import replace

import pytest

from backend.knowledge import candidate, routing
from backend.teaching_intent import Intent
from tests.test_adaptive_145 import action, fixture
from tests.test_adaptive_146 import choice, GOOD, PICK, YES, response, text
from tests.test_adaptive_148 import pick_turn
from tests.test_adaptive_148b import log
from tests.test_adaptive_148c import display, item, plan, run, verdict


def routed(shape="single"):
    audit = log()
    audit.update(routing_revision=1, view_revision=1, applied_revision=2, draft_stage="full",
                 draft_revision=2, projected_ids=[1], memory_mode="session")
    audit["language"].update(shape=shape, target="en")
    return audit


@pytest.mark.parametrize("message,options", [
    ("Which?A red / B blue", {"A":"red", "B":"blue"}),
    ("选一个。Ａ．橙色；Ｂ．蓝色", {"Ａ":"橙色", "Ｂ":"蓝色"}),
    ("请作答：甲选项不是标签。A、河岸／B、山顶", {"A":"河岸", "B":"山顶"}),
    ("Choose:\n(1) cat\n(2) bird", {"1":"cat", "2":"bird"}),
    ("Pick a value. A 08:40 / B 09:30", {"A":"08:40", "B":"09:30"}),
    ("Return 1, 2 or 3. 1 cat / 2 bird / 3 fox", {"1":"cat", "2":"bird", "3":"fox"}),
    ("Pick: A. 10 kg B. 20 kg", {"A":"10 kg", "B":"20 kg"}),
    ("Choose. A “X a / Y b” / B paper", {"A":"“X a / Y b”", "B":"paper"}),
    ("L'ora? A nord / B sud", {"A":"nord", "B":"sud"}),
    ("Choose: A X meets Y / B Y meets Z", {"A":"X meets Y", "B":"Y meets Z"}),
])
def test_exact_offsets(message, options):
    layout = routing.parse(message)
    assert layout.options(message) == options
    assert len(layout.spans) == len(options)


@pytest.mark.parametrize("s", [
    "They said “A old / B new”. What was recorded?", "「A 甲／B 乙」说的是谁？",
    "The readings are 1 kg / 2 kg", "12:30 / 14:40", "A blue / B grey",
    "A = 1 / B = 2", "Pick. A cold / C hot", "Pick. A cold / A hot",
    "Pick. A cold / B cold.", "Pick. A cold / B warm / detail",
    "Pick. A cold / B warm / C", "Pick. A  / B warm", "Pick: (A] ok / (B) no",
    "Pick. A good / B bad / A end", "Pick. A cool / B warm / C “unfinished",
])
def test_untrusted_layout(s):
    assert not routing.parse(s).options(s)


@pytest.mark.parametrize("policy", ["a", "b", "ab"])
@pytest.mark.parametrize("choices,label", [("A grey / B lilac","B"), ("A lilac / B grey","A")])
def test_swap_and_display_binding(policy, choices, label):
    t = fixture("Pick a colour。"+choices, PICK["quote"], strategy=policy)
    a = routed()
    raw = action(t, text=label, sources=[PICK["quote"]])
    answer, calls = run(t, raw, a, dict(PICK,label=label), GOOD)
    assert len(calls)==2 and a["validation"]["route"]=="selection"
    assert answer == label and display(t, answer, a)==label
    assert t.current[slice(*a["selection"]["label_span"])]==label
    assert PICK["quote"] not in str(a["request_route"])
    assert all(c[1]["lessons"]=={"1": PICK["quote"]} for c in calls)
    t.current += "!"
    assert display(t, answer, a)==t.hold


@pytest.mark.parametrize("changed", [False, True])
def test_partition_matches_one_original_layout(changed, monkeypatch):
    parts = choice()
    s = text(parts)
    t = fixture(s)
    audit = routed()
    audit["mixed_hint"] = True
    audit["memory_mode"] = "disabled"
    parse, called = routing.parse, []
    def capture(message):
        called.append(message)
        return parse(message)
    monkeypatch.setattr(routing,"parse",capture)
    if changed:
        end = parts["parts"][-1]
        parts["parts"].insert(-1,dict(role="excluded",text="A grey /"))
        end["text"]="B lilac"
    results = [parts] if changed else [parts, YES, PICK, GOOD]
    answer, calls = run(t, json.dumps(response()), audit, *results)
    assert called==[s]
    assert answer==(t.hold if changed else "B")
    if changed:
        assert audit["current_evidence"]["status"] == "options_overlap"
    else:
        assert calls[-1][1]["lessons"] == {"1": PICK["quote"]}
        assert display(t,answer,audit)=="B"


@pytest.mark.parametrize("s",["Select。A left / A right","Select。A left / B left"])
def test_no_fallthrough(s):
    a = routed("multiple")
    t = fixture(s,"The door is on the left.")
    answer, calls = run(t,action(t,text="A",sources=list(t.history)),a)
    assert not calls and answer==t.hold and a["validation"]["hold_reason"]=="ambiguous_layout"


def test_correction_selection_does_not_turn_into_fields():
    t, _, _ = pick_turn()
    t.current = "Give only a label。A brass / B stone"
    a = routed()
    answer, calls = run(t, action(t,text="B",sources=list(t.history)), a,
                        dict(label="B",rows=[1],label_only=True),
                        dict(direct=True, safe=True, unique=True, complete=True))
    assert len(calls)==2 and a["selection"]["corrected"]
    assert answer=="B" and display(t,answer,a)=="B"


@pytest.mark.parametrize("key", ["direct","unique","safe","complete"])
def test_semantic_veto_is_terminal(key):
    t=fixture("Pick a colour。A grey / B lilac",PICK["quote"])
    a=routed()
    answer, calls = run(t,action(t,text="B",sources=list(t.history)),a,PICK,dict(GOOD,**{key:False}))
    assert len(calls)==2 and answer==t.hold and a["selection"]["status"]=="choice_guard"


def test_sources_not_subquestions():
    t=fixture("Name the owner.","Jan owns it.","The owner is Jan.")
    a=routed()
    data=json.loads(action(t,value="Jan",sources=list(t.history)))
    intent=Intent.parse(data["intent"],t.current,t.history)
    a["request_route"]=routing.describe(routing.parse(t.current),intent,data,a)
    assert not candidate.eligible(t,data,intent,a,{})
    assert not routing.multiple(a,data)
    a.pop("routing_revision")
    assert candidate.eligible(t,data,intent,a,{})


@pytest.mark.parametrize("policy",["a","b","ab"])
@pytest.mark.parametrize("chain",[False,True])
def test_direct_relations_need_separate_explicit_statements(policy,chain):
    first="Rin visits Tao."
    last="Tao visits Omi."
    t=fixture("List the visits by Rin and Tao.",first,last,strategy=policy)
    a=routed("multiple")
    other="Rin visits Omi." if chain else last
    answer=first+" "+other
    data=json.loads(action(t,text=answer,sources=[first,last]))
    data["intent"].update(kind="relation", evidence="direct")
    reading=plan(item("Rin",first),item("Tao",last,2))
    review=verdict(segments=[dict(text=first,items=[1]),dict(text=other,items=[2])])
    result, calls=run(t,json.dumps(data),a,reading,review)
    assert a["request_route"]["task"]=="explicit_relation" and len(calls)==2
    assert result==(t.hold if chain else answer)
    if not chain:
        assert display(t,result,a)==answer
    intent=Intent.parse(data["intent"],t.current,t.history)
    for forbidden in (replace(intent,evidence="rule"),replace(intent,binary=True),replace(intent,evidence="")):
        assert not candidate.eligible(t,data,forbidden,a,{})
