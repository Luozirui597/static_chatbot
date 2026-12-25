"""Synthetic aligned translations. No external model or project database."""
import json

import pytest

from backend.knowledge import alignment, budget
from tests.test_adaptive_148c import display, item, plan, run
from tests.test_adaptive_148h import check, trial


SRC = ["Die Brücke L2 öffnet um 15:30.", "Der Garten bleibt außer am Dienstag bis 19:45 geöffnet.",
       "Das Archiv ist nicht geöffnet."]
OUT = ["Bridge L2 opens at 15:30.", "The garden stays open until 19:45 except on Tuesday.",
       "The archive is not open."]


def pieces(values=OUT):
    return dict(pieces=[dict(part=i,text=v) for i,v in enumerate(values,1)])


def approval(values=OUT, **kw):
    return check(values, **dict(dict(language=True,same_act=True,translation_faithful=True),**kw))


def setup(policy="b"):
    t,raw,a,reading=trial(policy=policy, pieces=SRC, facts=SRC)
    a.update(alignment_revision=1)
    return t,raw,a,reading,check(SRC,ready=False)


@pytest.mark.parametrize("policy", ["a","b","ab"])
def test_full_translation_reuses_answer_verifier(policy):
    t,raw,a,read,first=setup(policy)
    answer,calls=run(t,raw,a,read,first,pieces(),approval())
    assert len(calls)==4 and display(t,answer,a)==" ".join(OUT)
    assert [p["evidence"] for p in calls[2][1]["parts"]]==[[v] for v in SRC]
    assert calls[3][1]["original"]==" ".join(SRC)
    assert calls[3][1]["lessons"]==calls[1][1]["lessons"]
    assert calls[3][1]["reading"]==calls[1][1]["reading"]
    assert a["alignment"]["status"]=="rendered" and "repair_stage" not in a
    assert "Garten" not in json.dumps(a["alignment"])
    a["alignment_revision"]=2
    assert display(t,answer,a)==t.hold


@pytest.mark.parametrize("case",["identity","duplicate","missing","swapped","numeric","code","question","blank"])
def test_one_shared_repair_starts_from_approved_source(case):
    t,raw,a,read,first=setup()
    bad=pieces()
    if case=="identity":
        bad=pieces(SRC)
    if case=="duplicate":
        bad["pieces"][1]["part"]=1
    if case=="missing":
        bad["pieces"].pop()
    if case=="swapped":
        bad=pieces([OUT[1],OUT[0],OUT[2]])
    if case=="numeric":
        bad=pieces([OUT[0].replace("15:30","30:15"),*OUT[1:]])
    if case=="code":
        bad=pieces([OUT[0].replace("L2","K2"),*OUT[1:]])
    if case=="question":
        bad["pieces"][0]["text"]+="?"
    if case=="blank":
        bad["pieces"][0]["text"]=" "
    answer,calls=run(t,raw,a,read,first,bad,pieces(),approval())
    assert display(t,answer,a)==" ".join(OUT)
    assert len(calls)==5 and a["repair_stage"]=="language"
    assert calls[2][1]["parts"]==calls[3][1]["parts"] and calls[3][1]["repair"]["reason"]
    assert not budget.repair_once(a,"again")


@pytest.mark.parametrize("key",["language","same_act","translation_faithful","ready","bound","direct",
                                "complete","unambiguous","faithful","declarative","format_ok","segments","schema"])
def test_translation_veto_is_terminal(key):
    t,raw,a,read,first=setup()
    review=approval()
    if key=="segments":
        review["segments"]=[dict(text=" ".join(OUT),items=[1,2,3])]
    elif key=="schema":
        review.pop("language")
    else:
        review[key]=False
        if key!="ready":
            review["issues"]=[dict(item=2,issue="wrong_polarity")]
    answer,calls=run(t,raw,a,read,first,pieces(),review)
    assert answer==t.hold and len(calls)==4
    assert a["alignment"]["status"]=="rejected" and "validated_output" not in a


def test_failure_with_spent_budget_never_displays_source():
    t,raw,a,read,first=setup()
    budget.repair_once(a,"connection")
    answer,calls=run(t,raw,a,read,first,pieces(SRC))
    assert len(calls)==3 and answer==t.hold
    assert a["repair_stage"]=="connection" and a["alignment"]["reason"]=="unchanged"


def test_unknown_field_remains_unknown():
    t,raw,a,read,first=setup()
    read["items"][-1]["refs"]=[]
    first["absent"]=[3]
    orig=[*SRC[:2],"Zum Archiv fehlen Informationen."]
    raw=json.loads(raw)
    raw.update(text=" ".join(orig),sources=SRC[:2])
    first=check(orig,ready=False,absent=[3])
    final=[*OUT[:2],"I cannot confirm the archive hours."]
    for missing,ok in [([],False),([3],True)]:
        turn,_,audit,_,_=setup()
        answer,calls=run(turn,json.dumps(raw),audit,read,first,pieces(final),approval(final,absent=missing))
        assert calls[2][1]["parts"][-1]["evidence"]==[]
        assert answer==(" ".join(final) if ok else turn.hold)


@pytest.mark.parametrize("s,t", [("B2","C2"), ("9:30","30:9"), ("−6 kg","6 kg"),
                                 ("7/8","7.8"), ("x=5","x<5"), ("35%","35")])
def test_numeric_identity(s,t):
    assert not alignment.invariant(s,t)
