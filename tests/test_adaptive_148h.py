"""Bounded report repair with fixed replies, no live service."""
import json

import pytest

from backend.knowledge import budget
from tests.test_adaptive_145 import action, fixture
from tests.test_adaptive_148c import display, item, plan, run, verdict
from tests.test_adaptive_148g import routed

Q = "Describe the pier, the garden and the annex."
FACTS = ["The pier opens only at noon.", "The garden closes at dusk.", "The annex is open except on Fridays."]
DRAFT = ["The pier opens.", "At dusk the garden closes.", "The annex is open."]


def check(pieces, defects=None, **kw):
    issues = [dict(item=n, issue=reason) for n, reason in (defects or [])]
    segments = [dict(text=p, items=[n]) for n,p in enumerate(pieces, 1) if p]
    return verdict(segments=segments, issues=issues, **kw)


def trial(policy="b", pieces=DRAFT, facts=FACTS, relation=False):
    t = fixture(Q, *facts, strategy=policy)
    a = routed("multiple")
    a.update(local_revision=1, projected_ids=[11,12,13])
    data = json.loads(action(t, text=" ".join(p for p in pieces if p), sources=list(facts)))
    if relation:
        data["intent"].update(kind="relation", evidence="direct")
    return t, json.dumps(data), a, plan(*(item(key, quote, n) for n,(key,quote) in
                            enumerate(zip(("pier","garden","annex"),facts),1)))


def omitted(parts=DRAFT):
    return check(parts, [(1,"missing_condition"),(3,"missing_contrast")], complete=False)


FIXED = [FACTS[0], DRAFT[1], FACTS[2]]


@pytest.mark.parametrize("policy", ["a","ab","b"])
@pytest.mark.parametrize("mode", ["session","agent"])
def test_atomic_two_repairs_and_untouched_paraphrase(policy, mode):
    t, raw, a, read = trial(policy)
    a["memory_mode"]=mode
    answer,calls = run(t,raw,a,read,omitted(),check(FIXED))
    assert len(calls)==3 and display(t,answer,a)==" ".join(FIXED)
    assert calls[1][1]["lessons"]==calls[2][1]["lessons"]
    assert calls[1][1]["reading"]==calls[2][1]["reading"]
    assert calls[2][1]["display"]==answer and calls[1][1]["display"]==" ".join(DRAFT)
    assert a["repair_stage"]=="draft_local" and not budget.repair_once(a,"other")
    trace=a["draft"]["local"]
    assert trace["status"]=="rendered" and trace["items"]==[1,3]
    assert "garden" not in json.dumps(trace)
    for c in trace["changes"]:
        assert answer[slice(*c["revised"])]==FACTS[c["item"]-1]
        assert " ".join(DRAFT)[slice(*c["original"])]==DRAFT[c["item"]-1]
    assert display(t,answer+"!",a)==t.hold


@pytest.mark.parametrize("n",[1,2,3])
def test_missing_whole_item_at_one_boundary(n):
    pieces=FACTS.copy()
    pieces[n-1]=""
    t,raw,a,read=trial(pieces=pieces)
    bad=check(pieces, [(n,"missing_item")],complete=False)
    answer,calls=run(t,raw,a,read,bad,check(FACTS))
    assert answer==" ".join(FACTS) and len(calls)==3
    change,=a["draft"]["local"]["changes"]
    assert change["original"][0]==change["original"][1]


@pytest.mark.parametrize("policy",["a","b","ab"])
def test_direct_time_claim_and_original_relation_guards(policy):
    pieces=["The pier opens at dusk.",*FACTS[1:]]
    t,raw,a,read=trial(policy,pieces,relation=True)
    bad=check(pieces,[(1,"wrong_time")],bound=False,faithful=False)
    answer,calls=run(t,raw,a,read,bad,check(FACTS))
    assert len(calls)==3 and display(t,answer,a)==" ".join(FACTS)
    assert not t.question and not t.conclusion


def test_no_new_relation_even_if_both_reviews_overlook_it():
    pieces=["The pier opens at dusk.", "The pier owns the garden.", FACTS[2]]
    t,raw,a,read=trial(pieces=pieces,relation=True)
    bad=check(pieces,[(1,"wrong_time")],bound=False,faithful=False)
    answer,_=run(t,raw,a,read,bad,check([FACTS[0],*pieces[1:]]))
    assert answer==t.hold and a["draft"]["local"]["status"]=="rejected"
    assert a["draft"]["reason"]=="relation_support"


@pytest.mark.parametrize("defect",["wrong_subject","wrong_polarity","wrong_unit","wrong_value",
                         "not_direct","unsafe","ambiguous","unsupported","layout_violation","missing_owner"])
def test_no_free_rewrite(defect):
    t,raw,a,read=trial()
    bad=check(DRAFT,[(1,defect)],faithful=False)
    answer,calls=run(t,raw,a,read,bad)
    assert len(calls)==2 and answer==t.hold and "repair_stage" not in a
    assert not a["draft"]["local"]["attempted"]


@pytest.mark.parametrize("reason",["shared","coupled","repeated","global","mismatch","unclear",
                                   "spent","pending","swapped","duplicate","dispute","span","incomplete"])
def test_unbound_or_unsafe_not_repaired(reason):
    t,raw,a,read=trial()
    bad=omitted()
    if reason=="shared":
        read["items"][1]["refs"]=read["items"][0]["refs"]
    if reason=="coupled":
        bad["segments"]=[dict(text=" ".join(DRAFT),items=[1,2,3])]
    if reason=="repeated":
        read["items"][1]["request"]="pier"
    if reason=="global":
        bad["issues"][0]["item"]=0
    if reason=="mismatch":
        bad["segments"][1]["text"]="unseen"
    if reason=="unclear":
        bad["unambiguous"]=False
    if reason=="spent":
        budget.repair_once(a,"connection")
    if reason=="pending":
        bad["ready"]=False
    if reason=="swapped":
        bad["segments"][0]["items"]=[2]
    if reason=="duplicate":
        bad["issues"][1]["item"]=1
    if reason=="dispute":
        a["unresolved_fields"]=[{"row":1}]
    if reason=="span":
        read["items"][0]["refs"][0]["quote"]="only at noon"
    if reason=="incomplete":
        bad["issues"][0]["issue"]="wrong_time"
    answer,calls=run(t,raw,a,read,bad)
    assert len(calls)==2 and answer==t.hold
    assert a["draft"]["local"]["status"]=="blocked"
    assert a.get("repair_stage")==("connection" if reason=="spent" else None)


@pytest.mark.parametrize("second",["another_error","malformed","regroup","translation","swap"])
def test_whole_answer_recheck_is_terminal(second):
    t,raw,a,read=trial()
    review=check(FIXED)
    if second=="another_error":
        review=omitted(FIXED)
    if second=="malformed":
        review={}
    if second=="regroup":
        review["segments"]=[dict(text=" ".join(FIXED),items=[1,2,3])]
    if second=="translation":
        review["ready"]=False
    if second=="swap":
        review["segments"][0]["items"]=[3]
        review["segments"][2]["items"]=[1]
    answer,calls=run(t,raw,a,read,omitted(),review)
    assert len(calls)==3 and answer==t.hold and "validated_output" not in a
    assert a["draft"]["local"]["status"]=="rejected"
    assert a["repair_stage"]=="draft_local"


def test_success_unmodified_and_legacy_opt_out():
    t,raw,a,read=trial(pieces=FACTS)
    answer,calls=run(t,raw,a,read,check(FACTS))
    assert display(t,answer,a)==" ".join(FACTS)
    assert len(calls)==2 and "local" not in a["draft"] and "repair_stage" not in a
    t,raw,a,read=trial()
    del a["local_revision"]
    answer,calls=run(t,raw,a,read,omitted())
    assert answer==t.hold and len(calls)==2 and "local" not in a["draft"]
