"""Integrated stage: no extra authority from labels or reviewer metadata."""
import json
import pytest
from tests.test_adaptive_145 import action, fixture
from tests.test_adaptive_148c import display, plan, item, run
from tests.test_adaptive_148g import routed
from tests.test_adaptive_148h import check


def example(policy="b", case="valid"):
    lessons=["The festival lists pottery in August.", "The festival lists sculpture in April."]
    shown=["In August the festival lists pottery.", "In April the festival lists sculpture."]
    if case=="chain":
        shown[0]="In August the festival lists sculpture."
    if case=="inverse":
        lessons[0]="August visits pottery."
        shown[0]="pottery visits August."
    if case=="number":
        shown[0]="In August the festival lists pottery 17."
    t=fixture("Match August and April to activities.",*lessons,strategy=policy)
    a=routed("multiple")
    a.update(integration_revision=1,local_revision=1,alignment_revision=1)
    data=json.loads(action(t,text=" ".join(shown),sources=lessons))
    data["intent"].update(kind="relation",evidence="direct")
    r=plan(item("August",lessons[0]),item("April",lessons[1],2))
    v=check(shown)
    for i,(key,val) in enumerate([("August","pottery"),("April","sculpture")]):
        r["items"][i]["attribute"]=dict(key=key,value=val,phrase=lessons[i].rstrip("."))
        v["segments"][i]["explicit_attribute"]=True
    if case=="unsupported":
        r["items"][0]["attribute"]["phrase"]="pottery August"
    if case=="changed_key":
        r["items"][0]["attribute"]["key"]="festival"
    if case=="wrong_value":
        r["items"][0]["attribute"]["value"]="sculpture"
    if case=="no_review":
        v["segments"][0].pop("explicit_attribute")
    if case=="no_reader":
        r["items"][0].pop("attribute")
    if case=="other_source":
        r["items"][0]["refs"]+=r["items"][1]["refs"]
    if case=="legacy":
        a.pop("integration_revision")
    if case=="overlap":
        r["items"][0]["attribute"]["value"]="August"
    if case=="veto":
        v.update(bound=False,issues=[dict(item=1,issue="wrong_subject")])
    return t,json.dumps(data),a,r,v


@pytest.mark.parametrize("policy",["a","b","ab"])
def test_order_of_words_can_change_without_changing_facts(policy):
    t,raw,a,r,v=example(policy)
    result,calls=run(t,raw,a,r,v)
    assert len(calls)==2 and display(t,result,a)==json.loads(raw)["text"]
    assert all(x["status"]=="attribute" for x in a["draft"]["relations"])
    assert not t.conclusion and not t.question
    a["integration_revision"]=2
    assert display(t,result,a)==t.hold


@pytest.mark.parametrize("case",["unsupported","changed_key","wrong_value","no_review","no_reader",
                                 "chain","inverse","number","other_source","overlap","veto"])
def test_no_direct_claim_by_single_vote_or_recombination(case):
    t,raw,a,r,v=example(case=case)
    result,calls=run(t,raw,a,r,*([v] if case!="number" else []))
    assert result==t.hold and "validated_output" not in a
    assert not t.conclusion and not t.question


def test_legacy_schema_and_literal_route_are_separate():
    t,raw,a,r,v=example(case="legacy")
    for x in r["items"]:
        x.pop("attribute")
    for x in v["segments"]:
        x.pop("explicit_attribute")
    result,_=run(t,raw,a,r,v)
    assert result==t.hold and "relations" not in a["draft"]


@pytest.mark.parametrize("cue,ok", [
    ("operating window", True), ("", False), ("absent", False),
    ("12 ms", False), ("pulse", False), ("36 ms", False), (".", False),
])
def test_new_bounds_cannot_be_grounded_by_endpoint_or_subject(cue, ok):
    from backend.knowledge.revision import BoundedEditCheck, bound_interval
    from tests.test_adaptive_148b import approval
    text = "Correct the pulse operating window from 12 ms to 36 ms."
    check = BoundedEditCheck(**approval(value="from 12 ms to 36 ms", subject="pulse",
                                       form="interval"), bounds_cue=cue)
    record = {}
    assert bound_interval(text, "12 ms", check, record) is ok
    if ok:
        assert text[slice(*record["bounds_cue"])] == cue
    else:
        assert record["failure"] == "uncertain_interval_origin"


@pytest.mark.parametrize("value,form,cue,status", [
    ("36 ms", "single", "", "active"),
    ("from 12 ms to 36 ms", "interval", "", "unresolved"),
    ("from 12 ms to 36 ms", "interval", "operating window", "active"),
    ("from 12 ms to 36 ms", "interval", "pulse", "unresolved"),
])
def test_interval_origin_integration(value, form, cue, status):
    from dataclasses import replace
    from backend.knowledge import revision
    from tests.test_adaptive_145b import Checks, prepare, turn_for
    from tests.test_adaptive_148b import approval, log
    text = ("Correct the pulse operating window from 12 ms to 36 ms."
            if cue else "Correct the pulse from 12 ms to 36 ms.")
    t = turn_for(text, "The pulse is 12 ms. The case is white.")
    t.intent = replace(t.intent, update="correct", retired="12 ms", replacement=value)
    a = dict(log(), applied_revision=2, guard_revision=1, binding_revision=1, integration_revision=2)
    ask = Checks(dict(act="correct", row=1, old="12 ms", new=value, cue="Correct"),
                 dict(approval(value=value, subject="pulse", form=form), bounds_cue=cue))
    result = prepare(t, ask, a)
    assert len(ask.calls) == 2 and revision.BOUNDS in ask.calls[-1][0]
    assert result.status == status
    if status == "unresolved":
        assert a["revision"]["edit"]["failure"] == "uncertain_interval_origin"
        assert not t.intent.replacement
